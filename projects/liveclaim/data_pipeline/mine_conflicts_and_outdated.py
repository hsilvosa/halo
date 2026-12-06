"""Compositional Side-A/Side-B CONFLICTING mining + multi-year OUTDATED_CLAIM enrichment for LiveClaim v1."""

from __future__ import annotations

import argparse
import json
import random
import re
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from projects.liveclaim.data_pipeline.build_dataset import (
    _teacher_verify,
    extract_relevant_excerpt,
)
from projects.liveclaim.data_pipeline.clients import (
    DEFAULT_PRIMARY_TEACHER,
    DEFAULT_VERIFY_TEACHER,
    FirecrawlClient,
    OpenRouterClient,
    TavilyClient,
    normalize_url,
)
from projects.liveclaim.data_pipeline.enrich_and_clean_v1 import (
    _dedup_and_filter_splits,
    _load_jsonl,
)
from projects.liveclaim.data_pipeline.sources_catalog import BLOCKED_DOMAINS
from projects.liveclaim.core.schema import (
    build_triage_messages,
    build_verify_messages,
    validate_verify_payload,
)
from projects.liveclaim.core.verifier import is_byte_exact_substring, score_verify_row

_YEAR_RE = re.compile(r"\b(202[0-6])\b")
_CHANGE_CUE_RE = re.compile(
    r"(down from|up from|previously|revised from|cut from|rose from|fell from|compared with|earlier forecast)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ConflictSeed:
    conflict_id: str
    split: str  # "train" | "val" | "test"
    vertical: str
    event_title: str
    event_date: str
    query_a: str
    query_b: str


CONFLICT_SEEDS: list[ConflictSeed] = [
    # --- TEST (22 seeds — disjoint countries/programs/metrics from train & val) ---
    ConflictSeed("cnf_uk_gdp_2025", "test", "central_banks_macro", "UK 2025 GDP Growth Outlook Panel", "2025-03-15", "IMF UK 2025 GDP growth forecast percent", "OECD UK 2025 GDP growth forecast percent"),
    ConflictSeed("cnf_switzerland_gdp_2025", "test", "central_banks_macro", "Switzerland 2025 Macro Briefing", "2025-03-15", "IMF Switzerland 2025 GDP growth forecast percent", "OECD Switzerland 2025 GDP growth forecast percent"),
    ConflictSeed("cnf_sweden_gdp_2025", "test", "central_banks_macro", "Nordic Economic Outlook Briefing", "2025-03-15", "IMF Sweden 2025 GDP growth forecast percent", "OECD Sweden 2025 GDP growth forecast percent"),
    ConflictSeed("cnf_poland_gdp_2025", "test", "central_banks_macro", "Central Europe Macro Outlook", "2025-03-15", "IMF Poland 2025 GDP growth forecast percent", "OECD Poland 2025 GDP growth forecast percent"),
    ConflictSeed("cnf_turkey_gdp_2025", "test", "central_banks_macro", "Emerging Markets Macro Forum", "2025-03-15", "IMF Turkey Turkiye 2025 GDP growth forecast percent", "OECD Turkiye Turkey 2025 GDP growth forecast percent"),
    ConflictSeed("cnf_indonesia_gdp_2025", "test", "central_banks_macro", "ASEAN Growth Briefing", "2025-03-15", "IMF Indonesia 2025 GDP growth forecast percent", "OECD Indonesia 2025 GDP growth forecast percent"),
    ConflictSeed("cnf_opec_iea_2026", "test", "energy_climate_policy", "Global Oil Demand 2026 Debate", "2025-04-15", "OPEC 2026 global oil demand growth forecast million barrels", "IEA 2026 global oil demand growth forecast million barrels"),
    ConflictSeed("cnf_iea_opec_peak_oil", "test", "energy_climate_policy", "Peak Oil Demand Timeline Debate", "2025-02-10", "IEA global oil demand peak before 2030 forecast", "OPEC rejects peak oil demand 2045 forecast"),
    ConflictSeed("cnf_irena_iea_hydrogen", "test", "energy_climate_policy", "Green Hydrogen 2030 Outlook", "2025-01-20", "IEA clean hydrogen production forecast 2030 million tonnes", "IRENA green hydrogen 2030 capacity forecast"),
    ConflictSeed("cnf_canalys_cp_smartwatch", "test", "tech_earnings", "Global Smartwatch Shipments Panel", "2025-03-01", "Counterpoint global smartwatch shipments 2024 market share decline growth", "Canalys global wearable band smartwatch shipments 2024"),
    ConflictSeed("cnf_wsts_semi_2025", "test", "tech_earnings", "Global Semiconductor Sales Forecast", "2025-02-15", "WSTS global semiconductor sales growth 2025 forecast percent", "Gartner global semiconductor revenue 2025 forecast percent"),
    ConflictSeed("cnf_gartner_idc_aisw", "test", "ai_tech_interviews", "Enterprise AI Software Spend Debate", "2025-02-20", "Gartner worldwide AI spending 2025 forecast", "IDC worldwide AI spending 2025 forecast"),
    ConflictSeed("cnf_un_wto_trade_2025", "test", "public_debates_briefings", "Global Trade Growth 2025 Panel", "2025-03-10", "WTO global merchandise trade volume growth 2025 forecast", "UNCTAD global trade growth 2025 forecast"),
    ConflictSeed("cnf_ssa_gdp_2025", "test", "central_banks_macro", "Sub-Saharan Africa Economic Outlook", "2025-02-01", "World Bank Sub-Saharan Africa 2025 GDP growth forecast", "IMF Sub-Saharan Africa 2025 GDP growth forecast"),
    ConflictSeed("cnf_noaa_wmo_temp_2024", "test", "health_science_briefings", "Global Climate Anomaly Briefing 2024", "2025-01-15", "NOAA 2024 global surface temperature anomaly Celsius", "Copernicus WMO 2024 global temperature anomaly 1.5C"),
    ConflictSeed("cnf_cbo_ss_insolvency", "test", "public_debates_briefings", "US Social Security Solvency Hearing", "2025-02-01", "Social Security Trustees report OASI trust fund depletion year 2033", "CBO Social Security trust fund exhaustion year projection"),
    ConflictSeed("cnf_gao_artemis_cost", "test", "health_science_briefings", "NASA Artemis Budget Hearing", "2024-12-10", "GAO NASA Artemis program cost estimate billion", "NASA OIG Artemis SLS Orion cost estimate billion"),
    ConflictSeed("cnf_crs_f35_cost", "test", "public_debates_briefings", "Defense Acquisition Hearing", "2024-11-15", "GAO F-35 lifecycle sustainment cost trillion", "Pentagon F-35 program cost estimate"),
    ConflictSeed("cnf_housing_shortage_us", "test", "public_debates_briefings", "US Housing Deficit Debate", "2024-10-20", "Freddie Mac US housing shortage units million", "Zillow Moody's US housing shortage million homes"),
    ConflictSeed("cnf_sp_moodys_default", "test", "central_banks_macro", "Corporate Credit Default Outlook", "2025-02-10", "S&P Global corporate default rate 2025 forecast percent", "Moody's speculative grade default rate 2025 forecast percent"),
    ConflictSeed("cnf_steel_demand_2025", "test", "central_banks_macro", "Global Steel Outlook Briefing", "2025-01-25", "World Steel Association global steel demand 2025 forecast", "OECD global steel market outlook 2025 capacity"),
    ConflictSeed("cnf_eia_gas_price_2025", "test", "energy_climate_policy", "US Retail Gasoline Price Outlook", "2025-02-15", "EIA STEO US regular gasoline price 2025 forecast gallon", "GasBuddy AAA US average gas price 2025 forecast"),
    ConflictSeed("cnf_norway_gdp_2025", "test", "central_banks_macro", "Norway Macro Forecast Briefing", "2025-04-22", "IMF World Economic Outlook Norway 2025 real GDP growth forecast", "OECD Economic Outlook Norway 2025 GDP growth forecast"),
    ConflictSeed("cnf_denmark_gdp_2025", "test", "central_banks_macro", "Denmark Macro Forecast Briefing", "2025-04-22", "IMF World Economic Outlook Denmark 2025 real GDP growth forecast", "OECD Economic Outlook Denmark 2025 GDP growth forecast"),
    ConflictSeed("cnf_finland_gdp_2025", "test", "central_banks_macro", "Finland Macro Forecast Briefing", "2025-04-22", "IMF World Economic Outlook Finland 2025 real GDP growth forecast", "OECD Economic Outlook Finland 2025 GDP growth forecast"),
    ConflictSeed("cnf_ireland_gdp_2025", "test", "central_banks_macro", "Ireland Macro Forecast Briefing", "2025-04-22", "IMF World Economic Outlook Ireland 2025 real GDP growth forecast", "OECD Economic Outlook Ireland 2025 GDP growth forecast"),
    ConflictSeed("cnf_austria_gdp_2025", "test", "central_banks_macro", "Austria Macro Forecast Briefing", "2025-04-22", "IMF World Economic Outlook Austria 2025 real GDP growth forecast", "OECD Economic Outlook Austria 2025 GDP growth forecast"),
    ConflictSeed("cnf_belgium_gdp_2025", "test", "central_banks_macro", "Belgium Macro Forecast Briefing", "2025-04-22", "IMF World Economic Outlook Belgium 2025 real GDP growth forecast", "OECD Economic Outlook Belgium 2025 GDP growth forecast"),
    ConflictSeed("cnf_portugal_gdp_2025", "test", "central_banks_macro", "Portugal Macro Forecast Briefing", "2025-04-22", "IMF World Economic Outlook Portugal 2025 real GDP growth forecast", "OECD Economic Outlook Portugal 2025 GDP growth forecast"),
    ConflictSeed("cnf_greece_gdp_2025", "test", "central_banks_macro", "Greece Macro Forecast Briefing", "2025-04-22", "IMF World Economic Outlook Greece 2025 real GDP growth forecast", "OECD Economic Outlook Greece 2025 GDP growth forecast"),
    ConflictSeed("cnf_czechia_gdp_2025", "test", "central_banks_macro", "Czechia Macro Forecast Briefing", "2025-04-22", "IMF World Economic Outlook Czechia 2025 real GDP growth forecast", "OECD Economic Outlook Czechia 2025 GDP growth forecast"),
    ConflictSeed("cnf_chile_gdp_2025", "test", "central_banks_macro", "Chile Macro Forecast Briefing", "2025-04-22", "IMF World Economic Outlook Chile 2025 real GDP growth forecast", "OECD Economic Outlook Chile 2025 GDP growth forecast"),
    ConflictSeed("cnf_colombia_gdp_2025", "test", "central_banks_macro", "Colombia Macro Forecast Briefing", "2025-04-22", "IMF World Economic Outlook Colombia 2025 real GDP growth forecast", "OECD Economic Outlook Colombia 2025 GDP growth forecast"),
    ConflictSeed("cnf_peru_gdp_2025", "test", "central_banks_macro", "Peru Macro Forecast Briefing", "2025-04-22", "IMF World Economic Outlook Peru 2025 real GDP growth forecast", "OECD Economic Outlook Peru 2025 GDP growth forecast"),
    ConflictSeed("cnf_vietnam_gdp_2025", "test", "central_banks_macro", "Vietnam Macro Forecast Briefing", "2025-04-22", "IMF World Economic Outlook Vietnam 2025 real GDP growth forecast", "OECD Economic Outlook Vietnam 2025 GDP growth forecast"),
    ConflictSeed("cnf_thailand_gdp_2025", "test", "central_banks_macro", "Thailand Macro Forecast Briefing", "2025-04-22", "IMF World Economic Outlook Thailand 2025 real GDP growth forecast", "OECD Economic Outlook Thailand 2025 GDP growth forecast"),
    ConflictSeed("cnf_malaysia_gdp_2025", "test", "central_banks_macro", "Malaysia Macro Forecast Briefing", "2025-04-22", "IMF World Economic Outlook Malaysia 2025 real GDP growth forecast", "OECD Economic Outlook Malaysia 2025 GDP growth forecast"),
    ConflictSeed("cnf_philippines_gdp_2025", "test", "central_banks_macro", "Philippines Macro Forecast Briefing", "2025-04-22", "IMF World Economic Outlook Philippines 2025 real GDP growth forecast", "OECD Economic Outlook Philippines 2025 GDP growth forecast"),
    ConflictSeed("cnf_south_africa_gdp_2025", "test", "central_banks_macro", "South Africa Macro Forecast Briefing", "2025-04-22", "IMF World Economic Outlook South Africa 2025 real GDP growth forecast", "OECD Economic Outlook South Africa 2025 GDP growth forecast"),
    ConflictSeed("cnf_saudi_arabia_gdp_2025", "test", "central_banks_macro", "Saudi Arabia Macro Forecast Briefing", "2025-04-22", "IMF World Economic Outlook Saudi Arabia 2025 real GDP growth forecast", "OECD Economic Outlook Saudi Arabia 2025 GDP growth forecast"),
    ConflictSeed("cnf_egypt_gdp_2025", "test", "central_banks_macro", "Egypt Macro Forecast Briefing", "2025-04-22", "IMF World Economic Outlook Egypt 2025 real GDP growth forecast", "OECD Economic Outlook Egypt 2025 GDP growth forecast"),
    ConflictSeed("cnf_new_zealand_gdp_2025", "test", "central_banks_macro", "New Zealand Macro Forecast Briefing", "2025-04-22", "IMF World Economic Outlook New Zealand 2025 real GDP growth forecast", "OECD Economic Outlook New Zealand 2025 GDP growth forecast"),

    # --- VAL (12 seeds) ---
    ConflictSeed("cnf_canada_gdp_2025", "val", "central_banks_macro", "Canada 2025 Economic Briefing", "2025-03-10", "IMF Canada 2025 GDP growth forecast percent", "OECD Canada 2025 GDP growth forecast percent"),
    ConflictSeed("cnf_australia_gdp_2025", "val", "central_banks_macro", "Australia 2025 Economic Briefing", "2025-03-10", "IMF Australia 2025 GDP growth forecast percent", "OECD Australia 2025 GDP growth forecast percent"),
    ConflictSeed("cnf_korea_gdp_2025", "val", "central_banks_macro", "South Korea 2025 Macro Panel", "2025-03-10", "IMF South Korea 2025 GDP growth forecast percent", "OECD Korea 2025 GDP growth forecast percent"),
    ConflictSeed("cnf_iea_eia_lng", "val", "energy_climate_policy", "US LNG Export Outlook Panel", "2025-02-10", "EIA US LNG exports 2025 forecast bcf", "IEA global LNG supply demand 2025 forecast"),
    ConflictSeed("cnf_idc_cp_foldable", "val", "tech_earnings", "Foldable Smartphone Market Briefing", "2025-02-20", "Counterpoint global foldable smartphone shipments 2024 growth", "TrendForce IDC foldable smartphone shipments 2024"),
    ConflictSeed("cnf_who_cdc_flu", "val", "health_science_briefings", "Global Influenza Burden Panel", "2025-01-20", "CDC US flu illnesses deaths 2023 2024 burden", "WHO global seasonal influenza burden deaths estimate"),
    ConflictSeed("cnf_gartner_forrester_cloud", "val", "ai_tech_interviews", "Enterprise Cloud Spend Outlook", "2025-02-01", "Gartner worldwide public cloud spending 2025 forecast", "IDC Forrester public cloud spending 2025 forecast"),
    ConflictSeed("cnf_wb_adb_seasia", "val", "central_banks_macro", "Southeast Asia Growth Briefing", "2025-02-15", "World Bank East Asia Pacific 2025 GDP growth forecast", "Asian Development Bank ADB Southeast Asia 2025 GDP growth forecast"),
    ConflictSeed("cnf_iea_irena_renewables", "val", "energy_climate_policy", "2030 Renewable Capacity Debate", "2025-01-15", "IEA global renewable power capacity 2030 tripling gap", "IRENA renewable capacity 2030 tripling target"),
    ConflictSeed("cnf_pew_gallup_remote", "val", "public_debates_briefings", "US Remote Work Trends Debate", "2024-11-10", "Pew Research US workers working from home percent", "Gallup US remote hybrid work percent"),
    ConflictSeed("cnf_cbo_omb_medicare", "val", "public_debates_briefings", "Federal Healthcare Spending Outlook", "2025-01-30", "CBO Medicare spending growth 2025 projection", "CMS National Health Expenditure projection 2025"),
    ConflictSeed("cnf_bnef_woodmac_offshore", "val", "energy_climate_policy", "Global Offshore Wind Outlook", "2025-01-20", "Wood Mackenzie global offshore wind 2030 forecast GW", "BloombergNEF global offshore wind forecast GW"),

    # --- TRAIN (36 seeds) ---
    ConflictSeed("cnf_us_gdp_2025", "train", "central_banks_macro", "US 2025 GDP Growth Panel", "2025-03-15", "IMF US 2025 GDP growth forecast percent", "OECD United States 2025 GDP growth forecast percent"),
    ConflictSeed("cnf_euro_gdp_2025", "train", "central_banks_macro", "Eurozone 2025 Growth Panel", "2025-03-15", "IMF Euro area 2025 GDP growth forecast percent", "ECB Euro area 2025 GDP growth projection percent"),
    ConflictSeed("cnf_china_gdp_2025", "train", "central_banks_macro", "China 2025 Growth Debate", "2025-03-15", "IMF China 2025 GDP growth forecast percent", "World Bank China 2025 GDP growth forecast percent"),
    ConflictSeed("cnf_germany_gdp_2025", "train", "central_banks_macro", "Germany 2025 Economic Panel", "2025-03-15", "IMF Germany 2025 GDP growth forecast percent", "OECD Germany 2025 GDP growth forecast percent"),
    ConflictSeed("cnf_japan_gdp_2025", "train", "central_banks_macro", "Japan 2025 Economic Panel", "2025-03-15", "IMF Japan 2025 GDP growth forecast percent", "OECD Japan 2025 GDP growth forecast percent"),
    ConflictSeed("cnf_india_gdp_2025", "train", "central_banks_macro", "India 2025 Economic Panel", "2025-03-15", "IMF India 2025 GDP growth forecast percent", "World Bank India 2025 GDP growth forecast percent"),
    ConflictSeed("cnf_brazil_gdp_2025", "train", "central_banks_macro", "Brazil 2025 Economic Panel", "2025-03-15", "IMF Brazil 2025 GDP growth forecast percent", "OECD Brazil 2025 GDP growth forecast percent"),
    ConflictSeed("cnf_mexico_gdp_2025", "train", "central_banks_macro", "Mexico 2025 Economic Panel", "2025-03-15", "IMF Mexico 2025 GDP growth forecast percent", "OECD Mexico 2025 GDP growth forecast percent"),
    ConflictSeed("cnf_france_gdp_2025", "train", "central_banks_macro", "France 2025 Economic Panel", "2025-03-15", "IMF France 2025 GDP growth forecast percent", "OECD France 2025 GDP growth forecast percent"),
    ConflictSeed("cnf_italy_gdp_2025", "train", "central_banks_macro", "Italy 2025 Economic Panel", "2025-03-15", "IMF Italy 2025 GDP growth forecast percent", "OECD Italy 2025 GDP growth forecast percent"),
    ConflictSeed("cnf_spain_gdp_2025", "train", "central_banks_macro", "Spain 2025 Economic Panel", "2025-03-15", "IMF Spain 2025 GDP growth forecast percent", "OECD Spain 2025 GDP growth forecast percent"),
    ConflictSeed("cnf_opec_iea_2025", "train", "energy_climate_policy", "2025 Oil Demand Growth Debate", "2025-02-15", "OPEC 2025 global oil demand growth forecast million barrels", "IEA 2025 global oil demand growth forecast million barrels"),
    ConflictSeed("cnf_idc_gartner_pc_2024", "train", "tech_earnings", "Global PC Shipments 2024 Panel", "2025-01-20", "IDC global PC shipments 2024 million units growth", "Gartner worldwide PC shipments 2024 million units growth"),
    ConflictSeed("cnf_idc_cp_phone_2024", "train", "tech_earnings", "Global Smartphone Market 2024", "2025-01-25", "IDC global smartphone shipments 2024 Apple Samsung market share", "Counterpoint global smartphone shipments 2024 Apple Samsung share"),
    ConflictSeed("cnf_canalys_idc_apple", "train", "tech_earnings", "Apple iPhone 2024 Shipments Debate", "2025-01-25", "IDC Apple iPhone 2024 shipments million market share", "Canalys Apple iPhone 2024 shipments million market share"),
    ConflictSeed("cnf_eia_seia_solar", "train", "energy_climate_policy", "US Solar Capacity Additions 2024", "2025-02-20", "EIA US utility scale solar capacity additions 2024 GW", "SEIA Wood Mackenzie US solar capacity installed 2024 GW"),
    ConflictSeed("cnf_iea_bnef_ev", "train", "energy_climate_policy", "Global EV Sales Forecast 2025", "2025-02-01", "IEA global electric car sales 2025 million market share", "BloombergNEF EV outlook 2025 global electric vehicle sales"),
    ConflictSeed("cnf_cbo_tf_tariffs", "train", "public_debates_briefings", "US Tariff Economic Impact Debate", "2025-02-15", "Tax Foundation tariff GDP revenue impact estimate", "PIIE Peterson Institute tariffs GDP inflation impact estimate"),
    ConflictSeed("cnf_cbo_tf_taxcuts", "train", "public_debates_briefings", "TCJA Tax Extension Deficit Debate", "2025-02-15", "CBO extending 2017 tax cuts 10 year deficit cost trillion", "Tax Foundation TCJA extension revenue dynamic estimate"),
    ConflictSeed("cnf_gs_ms_aicapex", "train", "ai_tech_interviews", "AI CapEx Return on Investment Debate", "2024-11-15", "Goldman Sachs AI capex 1 trillion ROI skepticism report", "Morgan Stanley AI capex hyperscaler spending forecast"),
    ConflictSeed("cnf_gs_mckinsey_jobs", "train", "ai_tech_interviews", "AI Automation Labor Impact Debate", "2024-10-10", "Goldman Sachs generative AI 300 million jobs exposed estimate", "IMF McKinsey AI global jobs impacted percent"),
    ConflictSeed("cnf_bls_adp_jobs", "train", "central_banks_macro", "US Payroll Revisions Debate", "2024-09-10", "BLS preliminary benchmark revision 818000 jobs 2024", "ADP vs BLS monthly US payroll job gains"),
    ConflictSeed("cnf_who_ihme_malaria", "train", "health_science_briefings", "Global Malaria Mortality Estimates", "2024-12-15", "WHO World Malaria Report global deaths 2023 estimate", "IHME Global Burden of Disease malaria deaths estimate"),
    ConflictSeed("cnf_iata_boeing_fleet", "train", "tech_earnings", "Commercial Aircraft Delivery Forecast", "2024-12-10", "IATA global airline passenger traffic 2025 forecast", "Boeing Commercial Market Outlook Airbus 20 year aircraft demand"),
    ConflictSeed("cnf_epoch_stanford_compute", "train", "ai_tech_interviews", "Frontier AI Training Cost Debate", "2024-10-20", "Stanford AI Index GPT-4 Gemini Ultra training cost million", "Epoch AI frontier AI training cost growth rate report"),
    ConflictSeed("cnf_un_ihme_pop", "train", "public_debates_briefings", "Global Population Peak Projections", "2024-08-15", "UN World Population Prospects 2024 peak population 10.3 billion", "IHME global population peak fertility Lancet forecast"),
    ConflictSeed("cnf_gartner_idc_server", "train", "tech_earnings", "AI Server Market Growth Panel", "2025-01-15", "TrendForce AI server shipments 2024 2025 growth", "IDC worldwide server market revenue 2024 growth"),
    ConflictSeed("cnf_eia_iea_coal", "train", "energy_climate_policy", "Global Coal Demand Outlook", "2025-01-10", "IEA Coal 2024 global coal demand record tonnes forecast", "Ember global coal power generation 2024 decline forecast"),
    ConflictSeed("cnf_counterpoint_idc_tablet", "train", "tech_earnings", "Global Tablet Shipments 2024", "2025-02-05", "IDC global tablet shipments 2024 million units growth", "Canalys global tablet shipments 2024 million units growth"),
    ConflictSeed("cnf_fed_ecb_neutral", "train", "central_banks_macro", "Neutral Interest Rate R-Star Debate", "2024-12-20", "Federal Reserve FOMC longer run neutral rate median 3.0", "New York Fed Laubach Williams r-star neutral rate estimate"),
    ConflictSeed("cnf_cbo_fed_inflation", "train", "central_banks_macro", "US Inflation Trajectory 2025", "2025-02-01", "Federal Reserve FOMC December 2024 SEP PCE inflation 2025 2.5", "CBO US inflation PCE CPI 2025 forecast"),
    ConflictSeed("cnf_who_idf_diabetes", "train", "health_science_briefings", "Global Diabetes Prevalence Debate", "2024-11-15", "WHO Lancet diabetes adults 800 million 2024", "International Diabetes Federation IDF global diabetes 537 million"),
    ConflictSeed("cnf_airbus_boeing_2024", "train", "tech_earnings", "Commercial Jet Deliveries 2024", "2025-01-15", "Airbus 2024 commercial aircraft deliveries 766", "Boeing 2024 commercial airplane deliveries 348"),
    ConflictSeed("cnf_synergy_canalys_cloud", "train", "tech_earnings", "Cloud Infrastructure Market Share 2024", "2025-02-10", "Synergy Research AWS Azure Google Cloud market share Q4 2024", "Canalys cloud infrastructure market share Q4 2024 AWS Azure"),
    ConflictSeed("cnf_eia_woodmac_battery", "train", "energy_climate_policy", "US Grid Battery Storage 2024", "2025-02-15", "EIA US battery storage capacity additions 2024 GW", "Wood Mackenzie ACP US energy storage installations 2024 GW"),
    ConflictSeed("cnf_oecd_imf_global_gdp", "train", "central_banks_macro", "Global GDP Growth 2025 Forum", "2025-02-01", "IMF World Economic Outlook January 2025 global growth 3.3", "World Bank Global Economic Prospects 2025 global growth 2.7"),
]


def _domain_of(url: str) -> str:
    return urlparse(url).netloc.lower().lstrip("www.")


def _propose_side_conflict_claims(
    or_client: OpenRouterClient,
    model: str,
    event_title: str,
    event_date: str,
    side_a: list[dict[str, Any]],
    side_b: list[dict[str, Any]],
) -> list[dict[str, str]]:
    all_sources = side_a + side_b
    src_text = "\n\n".join(
        f"[{s['source_id']}] ({s.get('published_date') or 'unknown'}) {s['title']}\n{s['content'][:1600]}"
        for s in all_sources
    )
    a_ids = [s["source_id"] for s in side_a]
    b_ids = [s["source_id"] for s in side_b]
    prompt = (
        "Inspect retrieved sources from Group A "
        f"({a_ids}) and Group B ({b_ids}) about '{event_title}'.\n"
        "Find concrete numeric or factual disagreements where Group A states one figure/value/"
        "year/conclusion and Group B states an INCOMPATIBLE DIFFERENT figure/value/year/conclusion "
        "for the EXACT SAME entity, metric, and time period.\n"
        "Write up to 2 direct, specific spoken claims (e.g., Claim 1 asserting Group A's exact "
        "number/target for that exact year/metric; Claim 2 asserting Group B's exact number/target "
        "for that exact year/metric) WITHOUT attribution ('according to...') and WITHOUT hedging "
        "('is forecast' is okay ONLY if both sources forecast the exact same metric+year with "
        "different numbers — even better, state 'will reach X' or 'is projected at X').\n"
        'Output JSON ONLY: {"claims": [{"atomic_claim": "...", "transcript_excerpt": "..."}]}\n\n'
        f"Event Date: {event_date}\n\nSources:\n{src_text}"
    )
    obj, _ = or_client.chat_json(
        model, [{"role": "user", "content": prompt}], temperature=0.2, max_tokens=500
    )
    if not obj or not isinstance(obj.get("claims"), list):
        return []
    out: list[dict[str, str]] = []
    for c in obj["claims"]:
        if isinstance(c, dict) and isinstance(c.get("atomic_claim"), str) and c["atomic_claim"].strip():
            out.append(c)
    return out[:2]


def _verify_side(
    or_client: OpenRouterClient,
    model: str,
    event_date: str,
    event_title: str,
    exc: str,
    claim: str,
    side_sources: list[dict[str, Any]],
) -> dict[str, Any] | None:
    res = _teacher_verify(or_client, model, event_date, event_title, exc, claim, side_sources)
    if not res:
        return None
    valid_ids = {s["source_id"] for s in side_sources}
    if validate_verify_payload(res, valid_ids):
        return None
    return res


def _assemble_single_source_conflict(
    sup_pairs: list[tuple[dict[str, Any], dict[str, Any]]],
    ref_pairs: list[tuple[dict[str, Any], dict[str, Any]]],
    neu_sources: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]] | None:
    """Assemble a clean S1..Sk bundle + schema-valid CONFLICTING gold from single-source checks."""
    chosen_sup = sup_pairs[:2]
    chosen_ref = ref_pairs[:2]
    rem_slots = max(0, 4 - len(chosen_sup) - len(chosen_ref))
    chosen_neu = neu_sources[:rem_slots]

    final_sources: list[dict[str, Any]] = []
    sup_ids: list[str] = []
    ref_ids: list[str] = []
    evidence: list[dict[str, str]] = []
    corr = ""

    for src, res in chosen_sup:
        sid = f"S{len(final_sources) + 1}"
        final_sources.append({k: v for k, v in dict(src, source_id=sid).items()})
        sup_ids.append(sid)
        for ev in res.get("evidence") or []:
            if ev.get("stance") == "SUPPORTS" and is_byte_exact_substring(
                ev.get("quote", ""), src["content"]
            ):
                evidence.append({"source_id": sid, "stance": "SUPPORTS", "quote": ev["quote"]})
                break

    for src, res in chosen_ref:
        sid = f"S{len(final_sources) + 1}"
        final_sources.append({k: v for k, v in dict(src, source_id=sid).items()})
        ref_ids.append(sid)
        if not corr:
            corr = (res.get("concise_correction") or "").strip()
        for ev in res.get("evidence") or []:
            if ev.get("stance") == "REFUTES" and is_byte_exact_substring(
                ev.get("quote", ""), src["content"]
            ):
                evidence.append({"source_id": sid, "stance": "REFUTES", "quote": ev["quote"]})
                break

    for src in chosen_neu:
        sid = f"S{len(final_sources) + 1}"
        final_sources.append({k: v for k, v in dict(src, source_id=sid).items()})

    if (
        not sup_ids
        or not ref_ids
        or not corr
        or not any(e["stance"] == "SUPPORTS" for e in evidence)
        or not any(e["stance"] == "REFUTES" for e in evidence)
    ):
        return None

    gold = {
        "mode": "live_verify",
        "verdict": "CONFLICTING",
        "temporal_status": "CURRENT",
        "supporting_source_ids": sup_ids,
        "refuting_source_ids": ref_ids,
        "evidence": evidence,
        "concise_correction": corr,
    }
    return final_sources, gold


def _scrape_query_side(
    query: str,
    tavily: TavilyClient,
    firecrawl: FirecrawlClient,
    forbidden_urls: set[str],
    used_domains: set[str],
    max_pages: int = 2,
    firecrawl_budget: int = 350,
) -> list[dict[str, Any]]:
    results = tavily.search(
        query, max_results=4, exclude_domains=BLOCKED_DOMAINS, search_depth="basic"
    )
    terms = re.findall(r"[A-Za-z0-9]{3,}", query)
    out: list[dict[str, Any]] = []
    for r in results:
        url = (r.get("url") or "").strip()
        if not url or url.lower().endswith(".pdf"):
            continue
        nu = normalize_url(url)
        dom = _domain_of(url)
        if nu in forbidden_urls or dom in used_domains:
            continue
        # Only gate uncached scrapes by firecrawl_budget; cached hits are free!
        if firecrawl.api_calls >= firecrawl_budget:
            # Allow scrape() only if already in cache
            import hashlib

            cache_file = firecrawl.cache_dir / f"{hashlib.sha256(nu.encode('utf-8')).hexdigest()}.json"
            if not cache_file.exists():
                continue
        scraped = firecrawl.scrape(url, min_chars=500)
        if not scraped:
            continue
        excerpt = extract_relevant_excerpt(scraped["markdown"], terms, max_chars=2100)
        if len(excerpt) < 250:
            continue
        used_domains.add(dom)
        forbidden_urls.add(nu)
        out.append(
            {
                "title": scraped.get("title") or r.get("title") or dom,
                "url": scraped["url"],
                "normalized_url": nu,
                "published_date": scraped.get("published_date"),
                "content": excerpt,
            }
        )
        if len(out) >= max_pages:
            break
    return out


def _has_multi_year_or_change_cues(sources: list[dict[str, Any]]) -> bool:
    blob = "\n".join(s["content"] for s in sources)
    years = set(_YEAR_RE.findall(blob))
    return len(years) >= 2 or bool(_CHANGE_CUE_RE.search(blob))


def _propose_2step_outdated(
    or_client: OpenRouterClient,
    model: str,
    event_date: str,
    event_title: str,
    sources: list[dict[str, Any]],
) -> dict[str, Any] | None:
    src_text = "\n\n".join(
        f"[{s['source_id']}] ({s.get('published_date') or 'unknown'}) {s['title']}\n{s['content'][:1600]}"
        for s in sources
    )
    prompt = (
        "Step 1: Inspect the sources for an explicit contrast between an OLDER/PRIOR-PERIOD "
        "number/status and a NEWER/CURRENT number/status for the SAME metric (e.g. 'down from X "
        "in 2023 to Y in 2024', 'previously 5.25%, now 4.50%', 'Q3 was X, Q4 reached Y').\n"
        "Copy one verbatim older_quote from a source stating the older number, and one verbatim "
        "newer_quote stating the newer/current number.\n"
        "Step 2: Write an outdated_spoken_claim in PRESENT tense asserting the OLDER figure as "
        "if it were still current on Event Date WITHOUT mentioning the older date/period.\n"
        'Output JSON ONLY: {"has_superseded_fact": true|false, "older_quote": "...", '
        '"newer_quote": "...", "outdated_spoken_claim": "...", "transcript_excerpt": "..."}\n\n'
        f"Event: {event_title} (Event Date: {event_date})\n\nSources:\n{src_text}"
    )
    obj, _ = or_client.chat_json(
        model, [{"role": "user", "content": prompt}], temperature=0.2, max_tokens=500
    )
    if not obj or obj.get("has_superseded_fact") is not True:
        return None
    oq = (obj.get("older_quote") or "").strip()
    nq = (obj.get("newer_quote") or "").strip()
    claim = (obj.get("outdated_spoken_claim") or "").strip()
    if not oq or not nq or oq == nq or not claim:
        return None
    blob = "\n".join(s["content"] for s in sources)
    if oq not in blob or nq not in blob:
        return None
    return obj


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compositional CONFLICTING and multi-year OUTDATED_CLAIM mining for LiveClaim v1."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "v1",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data_cache",
    )
    parser.add_argument(
        "--stats-path",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "artifacts" / "v1_dataset_stats.json",
    )
    parser.add_argument("--primary-teacher", default=DEFAULT_PRIMARY_TEACHER)
    parser.add_argument("--verify-teacher", default=DEFAULT_VERIFY_TEACHER)
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--firecrawl-budget", type=int, default=800)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    splits = {sp: _load_jsonl(args.data_dir / f"{sp}_eval.jsonl") for sp in ("test", "val", "train")}
    existing_event_ids = {sp: {r["event_id"] for r in splits[sp]} for sp in ("test", "val", "train")}
    existing_urls: dict[str, set[str]] = {sp: set() for sp in ("test", "val", "train")}
    for sp, rows in splits.items():
        for r in rows:
            for s in r.get("sources", []):
                if s.get("url"):
                    existing_urls[sp].add(normalize_url(s["url"]))

    tavily = TavilyClient(args.cache_dir)
    firecrawl = FirecrawlClient(args.cache_dir)
    or_client = OpenRouterClient(cache_dir=args.cache_dir)
    url_lock = threading.Lock()

    test_urls = set(existing_urls["test"])
    non_test_urls = existing_urls["train"] | existing_urls["val"]

    def _mine_seed(seed_item: ConflictSeed) -> list[dict[str, Any]]:
        sp = seed_item.split
        with url_lock:
            forbidden = set(non_test_urls) if sp == "test" else set(test_urls)
        used_doms: set[str] = set()
        side_a = _scrape_query_side(
            seed_item.query_a,
            tavily,
            firecrawl,
            forbidden,
            used_doms,
            max_pages=2,
            firecrawl_budget=args.firecrawl_budget,
        )
        side_b = _scrape_query_side(
            seed_item.query_b,
            tavily,
            firecrawl,
            forbidden,
            used_doms,
            max_pages=2,
            firecrawl_budget=args.firecrawl_budget,
        )
        if not side_a or not side_b:
            return []

        bundle: list[dict[str, Any]] = []
        side_a_labeled: list[dict[str, Any]] = []
        side_b_labeled: list[dict[str, Any]] = []
        for s in side_a:
            item = dict(s, source_id=f"S{len(bundle) + 1}")
            bundle.append(item)
            side_a_labeled.append(item)
        for s in side_b:
            item = dict(s, source_id=f"S{len(bundle) + 1}")
            bundle.append(item)
            side_b_labeled.append(item)

        if sp == "test":
            with url_lock:
                for s in bundle:
                    test_urls.add(s["normalized_url"])
        else:
            with url_lock:
                for s in bundle:
                    non_test_urls.add(s["normalized_url"])

        props = _propose_side_conflict_claims(
            or_client,
            args.primary_teacher,
            seed_item.event_title,
            seed_item.event_date,
            side_a_labeled,
            side_b_labeled,
        )
        accepted: list[dict[str, Any]] = []
        for p_idx, prop in enumerate(props):
            claim = prop["atomic_claim"].strip()
            exc = (prop.get("transcript_excerpt") or claim).strip()

            sup_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
            ref_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
            neu_sources: list[dict[str, Any]] = []

            for src in bundle:
                single = [dict(src, source_id="S1")]
                res = _verify_side(
                    or_client,
                    args.primary_teacher,
                    seed_item.event_date,
                    seed_item.event_title,
                    exc,
                    claim,
                    single,
                )
                if res and res.get("verdict") == "SUPPORTED":
                    sup_pairs.append((src, res))
                elif res and res.get("verdict") == "REFUTED":
                    ref_pairs.append((src, res))
                else:
                    neu_sources.append(src)

            if not sup_pairs or not ref_pairs:
                continue

            if sp == "test":
                agreed_sup: list[tuple[dict[str, Any], dict[str, Any]]] = []
                agreed_ref: list[tuple[dict[str, Any], dict[str, Any]]] = []
                for src, res in sup_pairs:
                    m_res = _verify_side(
                        or_client,
                        args.verify_teacher,
                        seed_item.event_date,
                        seed_item.event_title,
                        exc,
                        claim,
                        [dict(src, source_id="S1")],
                    )
                    if m_res and m_res.get("verdict") == "SUPPORTED":
                        agreed_sup.append((src, res))
                for src, res in ref_pairs:
                    m_res = _verify_side(
                        or_client,
                        args.verify_teacher,
                        seed_item.event_date,
                        seed_item.event_title,
                        exc,
                        claim,
                        [dict(src, source_id="S1")],
                    )
                    if m_res and m_res.get("verdict") == "REFUTED":
                        agreed_ref.append((src, res))
                sup_pairs, ref_pairs = agreed_sup, agreed_ref
                if not sup_pairs or not ref_pairs:
                    continue

            assembled = _assemble_single_source_conflict(sup_pairs, ref_pairs, neu_sources)
            if not assembled:
                continue
            final_sources, gold_c = assembled
            row = {
                "id": f"{sp}_{seed_item.conflict_id}_cnf_{p_idx:02d}",
                "mode": "live_verify",
                "split": sp,
                "vertical": seed_item.vertical,
                "event_id": seed_item.conflict_id,
                "event_date": seed_item.event_date,
                "event_title": seed_item.event_title,
                "transcript_excerpt": exc,
                "atomic_claim": claim,
                "sources": final_sources,
                "gold": gold_c,
            }
            sc = score_verify_row(json.dumps(gold_c), row)
            if not sc["strict_pass_with_temporal"] or sc["reward"] < 0.99:
                continue
            accepted.append(row)
        return accepted

    for sp in ("test", "val", "train"):
        sp_seeds = [
            s
            for s in CONFLICT_SEEDS
            if s.split == sp and s.conflict_id not in existing_event_ids[sp]
        ]
        added = 0
        with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
            futs = [pool.submit(_mine_seed, s) for s in sp_seeds]
            for fut in as_completed(futs):
                res = fut.result()
                splits[sp].extend(res)
                added += len(res)
        print(
            f"[{sp}] compositional conflict mining (remaining={len(sp_seeds)}): +{added} rows "
            f"(tavily={tavily.api_calls}, firecrawl_new={firecrawl.api_calls}, "
            f"llm={or_client.calls}, errors={or_client.errors})",
            flush=True,
        )

    # Keep existing verified OUTDATED_CLAIM rows intact without re-running the 0-yield loop.

    splits = _dedup_and_filter_splits(splits)

    summary: dict[str, Any] = {
        "primary_teacher": args.primary_teacher,
        "verify_teacher": args.verify_teacher,
        "splits": {},
        "mining_api_usage": {
            "tavily_api_calls": tavily.api_calls,
            "tavily_cache_hits": tavily.cache_hits,
            "firecrawl_api_calls": firecrawl.api_calls,
            "firecrawl_cache_hits": firecrawl.cache_hits,
            "llm": or_client.stats(),
        },
    }

    for sp in ("train", "val", "test"):
        rows = sorted(splits[sp], key=lambda r: r["id"])
        with (args.data_dir / f"{sp}_eval.jsonl").open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

        if sp in ("train", "val"):
            with (args.data_dir / f"{sp}_sft.jsonl").open("w", encoding="utf-8") as fh:
                for r in rows:
                    if r["mode"] == "live_triage":
                        msgs = build_triage_messages(
                            r["event_date"],
                            r["event_title"],
                            r["context_turns"],
                            r["target_turn"],
                        )
                    else:
                        msgs = build_verify_messages(
                            r["event_date"],
                            r["event_title"],
                            r["transcript_excerpt"],
                            r["atomic_claim"],
                            r["sources"],
                        )
                    msgs.append(
                        {"role": "assistant", "content": json.dumps(r["gold"], ensure_ascii=False)}
                    )
                    fh.write(
                        json.dumps({"id": r["id"], "mode": r["mode"], "messages": msgs}, ensure_ascii=False)
                        + "\n"
                    )

        triage_actions = Counter(
            r["gold"]["action"] for r in rows if r["mode"] == "live_triage"
        )
        verdicts = Counter(
            r["gold"]["verdict"] for r in rows if r["mode"] == "live_verify"
        )
        temporals = Counter(
            r["gold"]["temporal_status"] for r in rows if r["mode"] == "live_verify"
        )
        summary["splits"][sp] = {
            "total_rows": len(rows),
            "live_triage": dict(triage_actions),
            "live_verify": dict(verdicts),
            "temporal_status": dict(temporals),
        }

    args.stats_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
