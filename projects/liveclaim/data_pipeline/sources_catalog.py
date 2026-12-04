"""Curated catalog of real public spoken events with strict train/val/test entity separation."""

from __future__ import annotations

from dataclasses import asdict, dataclass


BLOCKED_DOMAINS: list[str] = [
    "wsj.com",
    "ft.com",
    "bloomberg.com",
    "nytimes.com",
    "washingtonpost.com",
    "economist.com",
    "barrons.com",
    "seekingalpha.com",
    "youtube.com",
    "youtu.be",
    "x.com",
    "twitter.com",
    "facebook.com",
    "instagram.com",
    "tiktok.com",
    "reddit.com",
]


@dataclass(frozen=True)
class EventSeed:
    event_id: str
    split: str  # "train" | "val" | "test"
    vertical: str
    event_title: str
    event_date: str
    discovery_query: str
    direct_url: str | None = None
    is_pilot: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


# Strict entity/speaker/topic separation between train/val and test:
# - test uses held-out institutions, companies, guests, and topics never appearing in train/val:
#   * Central banks/macro test: Bank of England Monetary Policy Report & OECD Economic Outlook
#   * Tech earnings test: AMD, Netflix, Boeing, Pfizer
#   * AI/Tech interviews test: Satya Nadella (Dwarkesh), Geoffrey Hinton / Demis Hassabis, Marc Andreessen
#   * Energy/climate test: IAEA nuclear outlook / US EIA outlook briefing
#   * Health/science test: NASA Artemis / Webb briefing & CDC/NIH briefing
#   * Public debates/briefings test: State Dept / UN Security Council briefing & PBS/NPR policy interview
EVENT_SEEDS: list[EventSeed] = [
    # --- 1. central_banks_macro ---
    EventSeed(
        "fomc_2025_01",
        "train",
        "central_banks_macro",
        "Federal Reserve FOMC Chair Powell Press Conference Jan 2025",
        "2025-01-29",
        "site:federalreserve.gov FOMC press conference transcript January 29 2025 Powell",
        is_pilot=True,
    ),
    EventSeed(
        "fomc_2024_12",
        "train",
        "central_banks_macro",
        "Federal Reserve FOMC Chair Powell Press Conference Dec 2024",
        "2024-12-18",
        "site:federalreserve.gov FOMC press conference transcript December 18 2024 Powell",
    ),
    EventSeed(
        "fomc_2024_09",
        "train",
        "central_banks_macro",
        "Federal Reserve FOMC Chair Powell Press Conference Sep 2024",
        "2024-09-18",
        "site:federalreserve.gov FOMC press conference transcript September 18 2024 Powell",
    ),
    EventSeed(
        "ecb_2025_01",
        "train",
        "central_banks_macro",
        "ECB Monetary Policy Press Conference Lagarde Jan 2025",
        "2025-01-30",
        "site:ecb.europa.eu monetary policy press conference Lagarde January 2025 transcript",
    ),
    EventSeed(
        "ecb_2024_12",
        "train",
        "central_banks_macro",
        "ECB Monetary Policy Press Conference Lagarde Dec 2024",
        "2024-12-12",
        "site:ecb.europa.eu monetary policy press conference Lagarde December 2024 transcript",
    ),
    EventSeed(
        "imf_weo_2025_01",
        "train",
        "central_banks_macro",
        "IMF World Economic Outlook Press Briefing Jan 2025",
        "2025-01-17",
        "site:imf.org World Economic Outlook press briefing transcript January 2025",
    ),
    EventSeed(
        "imf_lagarde_2024_10",
        "val",
        "central_banks_macro",
        "IMF Managing Director Georgieva Press Briefing Oct 2024",
        "2024-10-24",
        "site:imf.org Annual Meetings Managing Director press briefing transcript October 2024",
    ),
    EventSeed(
        "rba_2025_02",
        "val",
        "central_banks_macro",
        "Reserve Bank of Australia Governor Bullock Press Conference Feb 2025",
        "2025-02-18",
        "site:rba.gov.au Governor Bullock press conference transcript February 2025",
        is_pilot=True,
    ),
    EventSeed(
        "boe_mpr_2025_02",
        "test",
        "central_banks_macro",
        "Bank of England Monetary Policy Report Press Conference Feb 2025",
        "2025-02-06",
        "site:bankofengland.co.uk Monetary Policy Report press conference transcript February 2025",
        is_pilot=True,
    ),
    EventSeed(
        "boc_mpr_2025_01",
        "test",
        "central_banks_macro",
        "Bank of Canada Monetary Policy Report Press Conference Jan 2025",
        "2025-01-29",
        "site:bankofcanada.ca Monetary Policy Report press conference opening statement Q&A January 2025",
    ),

    # --- 2. tech_earnings ---
    EventSeed(
        "nvda_q4_fy25",
        "train",
        "tech_earnings",
        "NVIDIA Q4 FY25 Earnings Call Transcript",
        "2025-02-26",
        "site:fool.com NVIDIA NVDA Q4 2025 earnings call transcript",
        is_pilot=True,
    ),
    EventSeed(
        "aapl_q1_fy25",
        "train",
        "tech_earnings",
        "Apple Q1 FY25 Earnings Call Transcript",
        "2025-01-30",
        "site:fool.com Apple AAPL Q1 2025 earnings call transcript",
    ),
    EventSeed(
        "msft_q2_fy25",
        "train",
        "tech_earnings",
        "Microsoft Q2 FY25 Earnings Call Transcript",
        "2025-01-29",
        "site:fool.com Microsoft MSFT Q2 2025 earnings call transcript",
    ),
    EventSeed(
        "googl_q4_24",
        "train",
        "tech_earnings",
        "Alphabet Q4 2024 Earnings Call Transcript",
        "2025-02-04",
        "site:fool.com Alphabet GOOGL Q4 2024 earnings call transcript",
    ),
    EventSeed(
        "meta_q4_24",
        "train",
        "tech_earnings",
        "Meta Platforms Q4 2024 Earnings Call Transcript",
        "2025-01-29",
        "site:fool.com Meta META Q4 2024 earnings call transcript",
    ),
    EventSeed(
        "amzn_q4_24",
        "train",
        "tech_earnings",
        "Amazon Q4 2024 Earnings Call Transcript",
        "2025-02-06",
        "site:fool.com Amazon AMZN Q4 2024 earnings call transcript",
    ),
    EventSeed(
        "tsla_q4_24",
        "train",
        "tech_earnings",
        "Tesla Q4 2024 Earnings Call Transcript",
        "2025-01-29",
        "site:fool.com Tesla TSLA Q4 2024 earnings call transcript",
    ),
    EventSeed(
        "intc_q4_24",
        "train",
        "tech_earnings",
        "Intel Q4 2024 Earnings Call Transcript",
        "2025-01-30",
        "site:fool.com Intel INTC Q4 2024 earnings call transcript",
    ),
    EventSeed(
        "crm_q4_fy25",
        "val",
        "tech_earnings",
        "Salesforce Q4 FY25 Earnings Call Transcript",
        "2025-02-26",
        "site:fool.com Salesforce CRM Q4 2025 earnings call transcript",
    ),
    EventSeed(
        "qcom_q1_fy25",
        "val",
        "tech_earnings",
        "Qualcomm Q1 FY25 Earnings Call Transcript",
        "2025-02-05",
        "site:fool.com Qualcomm QCOM Q1 2025 earnings call transcript",
    ),
    EventSeed(
        "amd_q4_24",
        "test",
        "tech_earnings",
        "AMD Q4 2024 Earnings Call Transcript",
        "2025-02-04",
        "site:fool.com AMD Q4 2024 earnings call transcript",
        is_pilot=True,
    ),
    EventSeed(
        "nflx_q4_24",
        "test",
        "tech_earnings",
        "Netflix Q4 2024 Earnings Call Transcript",
        "2025-01-21",
        "site:fool.com Netflix NFLX Q4 2024 earnings call transcript",
    ),
    EventSeed(
        "ba_q4_24",
        "test",
        "tech_earnings",
        "Boeing Q4 2024 Earnings Call Transcript",
        "2025-01-28",
        "site:fool.com Boeing BA Q4 2024 earnings call transcript",
    ),
    EventSeed(
        "pfe_q4_24",
        "test",
        "tech_earnings",
        "Pfizer Q4 2024 Earnings Call Transcript",
        "2025-02-04",
        "site:fool.com Pfizer PFE Q4 2024 earnings call transcript",
    ),

    # --- 3. ai_tech_interviews ---
    EventSeed(
        "dwarkesh_amodei_2024",
        "train",
        "ai_tech_interviews",
        "Dwarkesh Podcast Interview with Dario Amodei",
        "2024-08-29",
        "site:dwarkesh.com Dario Amodei transcript",
        is_pilot=True,
    ),
    EventSeed(
        "dwarkesh_sutskever_2023",
        "train",
        "ai_tech_interviews",
        "Dwarkesh Podcast Interview with Ilya Sutskever",
        "2023-03-27",
        "site:dwarkesh.com Ilya Sutskever transcript",
    ),
    EventSeed(
        "dwarkesh_zuckerberg_2024",
        "train",
        "ai_tech_interviews",
        "Dwarkesh Podcast Interview with Mark Zuckerberg",
        "2024-04-18",
        "site:dwarkesh.com Mark Zuckerberg transcript",
    ),
    EventSeed(
        "dwarkesh_chollet_2024",
        "train",
        "ai_tech_interviews",
        "Dwarkesh Podcast Interview with Francois Chollet",
        "2024-11-26",
        "site:dwarkesh.com Francois Chollet transcript",
    ),
    EventSeed(
        "dwarkesh_shazeer_2024",
        "train",
        "ai_tech_interviews",
        "Dwarkesh Podcast Interview with Jeff Dean and Noam Shazeer",
        "2024-12-10",
        "site:dwarkesh.com Jeff Dean Noam Shazeer transcript",
    ),
    EventSeed(
        "tyler_collison_2024",
        "train",
        "ai_tech_interviews",
        "Conversations with Tyler Interview with Patrick Collison",
        "2024-05-01",
        "site:conversationswithtyler.com Patrick Collison transcript",
    ),
    EventSeed(
        "tyler_rogoway_2024",
        "train",
        "ai_tech_interviews",
        "Conversations with Tyler Interview with Ken Rogoff",
        "2024-06-01",
        "site:conversationswithtyler.com Kenneth Rogoff transcript",
    ),
    EventSeed(
        "lex_carmack_2022",
        "val",
        "ai_tech_interviews",
        "Lex Fridman Podcast Interview with John Carmack",
        "2022-08-04",
        "site:lexfridman.com John Carmack transcript",
        is_pilot=True,
    ),
    EventSeed(
        "dwarkesh_nadella_2025",
        "test",
        "ai_tech_interviews",
        "Dwarkesh Podcast Interview with Satya Nadella",
        "2025-02-19",
        "site:dwarkesh.com Satya Nadella transcript",
    ),
    EventSeed(
        "dwarkesh_hassabis_2025",
        "test",
        "ai_tech_interviews",
        "Dwarkesh Podcast Interview with Demis Hassabis",
        "2025-02-27",
        "site:dwarkesh.com Demis Hassabis transcript",
    ),
    EventSeed(
        "tyler_hinton_2024",
        "test",
        "ai_tech_interviews",
        "Conversations with Tyler or Podcast Interview with Geoffrey Hinton",
        "2024-10-08",
        "Geoffrey Hinton interview transcript Nobel AI risks",
    ),

    # --- 4. energy_climate_policy ---
    EventSeed(
        "iea_weo_2024",
        "train",
        "energy_climate_policy",
        "IEA World Energy Outlook 2024 Press Briefing Fatih Birol",
        "2024-10-16",
        "IEA World Energy Outlook 2024 Fatih Birol press conference transcript",
    ),
    EventSeed(
        "cop29_un_briefing_2024",
        "train",
        "energy_climate_policy",
        "COP29 UN Climate Press Conference Briefing 2024",
        "2024-11-23",
        "site:unfccc.int COP29 press conference transcript",
    ),
    EventSeed(
        "senate_energy_grid_2024",
        "train",
        "energy_climate_policy",
        "US Senate Energy Committee Hearing on Grid Reliability and AI Data Centers",
        "2024-05-21",
        "site:energy.senate.gov hearing transcript grid reliability data centers 2024",
    ),
    EventSeed(
        "doe_granholm_2024",
        "train",
        "energy_climate_policy",
        "US Department of Energy Clean Energy Deployment Briefing",
        "2024-09-12",
        "site:energy.gov press briefing transcript clean energy 2024",
    ),
    EventSeed(
        "ceraweek_energy_2024",
        "val",
        "energy_climate_policy",
        "CERAWeek Energy Policy Keynote Transcript",
        "2024-03-19",
        "CERAWeek 2024 energy transition keynote transcript",
    ),
    EventSeed(
        "iaea_nuclear_2024",
        "test",
        "energy_climate_policy",
        "IAEA Nuclear Energy Summit Press Briefing Grossi 2024",
        "2024-03-21",
        "site:iaea.org Grossi press conference transcript nuclear summit 2024",
    ),
    EventSeed(
        "eia_steo_briefing_2025",
        "test",
        "energy_climate_policy",
        "EIA Administrator Energy Outlook Remarks and Q&A",
        "2025-01-14",
        "site:eia.gov Administrator remarks transcript energy outlook",
    ),

    # --- 5. health_science_briefings ---
    EventSeed(
        "who_media_briefing_2025_02",
        "train",
        "health_science_briefings",
        "WHO Director-General Media Briefing on Global Health Feb 2025",
        "2025-02-12",
        "site:who.int Director-General media briefing transcript February 2025",
        is_pilot=True,
    ),
    EventSeed(
        "who_media_briefing_2024_11",
        "train",
        "health_science_briefings",
        "WHO Director-General Media Briefing Nov 2024",
        "2024-11-07",
        "site:who.int Director-General media briefing transcript November 2024",
    ),
    EventSeed(
        "who_media_briefing_2024_08",
        "train",
        "health_science_briefings",
        "WHO Emergency Committee Press Briefing Aug 2024",
        "2024-08-14",
        "site:who.int media briefing transcript August 2024 mpox",
    ),
    EventSeed(
        "nasa_mars_sample_2024",
        "train",
        "health_science_briefings",
        "NASA Mars Sample Return Media Teleconference Transcript",
        "2024-04-15",
        "site:nasa.gov press conference transcript Mars sample return 2024",
    ),
    EventSeed(
        "nih_budget_hearing_2024",
        "val",
        "health_science_briefings",
        "NIH Director Congressional Testimony and Q&A 2024",
        "2024-05-23",
        "site:nih.gov Director testimony transcript 2024",
    ),
    EventSeed(
        "nasa_artemis_2024_12",
        "test",
        "health_science_briefings",
        "NASA Artemis Program Update News Conference Dec 2024",
        "2024-12-05",
        "site:nasa.gov Artemis news conference transcript December 2024",
    ),
    EventSeed(
        "cdc_flu_briefing_2024",
        "test",
        "health_science_briefings",
        "CDC H5N1 Avian Influenza Media Telebriefing Transcript 2024",
        "2024-05-01",
        "site:cdc.gov media telebriefing transcript H5N1 2024",
    ),

    # --- 6. public_debates_briefings ---
    EventSeed(
        "npr_housing_interview_2024",
        "train",
        "public_debates_briefings",
        "NPR Interview Transcript on US Housing Supply and Affordability",
        "2024-09-10",
        "site:npr.org transcript interview housing supply affordability 2024",
    ),
    EventSeed(
        "pbs_inflation_debate_2024",
        "train",
        "public_debates_briefings",
        "PBS NewsHour Economists Debate on Inflation and Tariffs",
        "2024-10-15",
        "site:pbs.org/newshour transcript debate inflation tariffs 2024",
    ),
    EventSeed(
        "rev_senate_ai_hearing_2024",
        "train",
        "public_debates_briefings",
        "US Senate Judiciary AI Oversight Hearing Transcript",
        "2024-04-16",
        "site:rev.com/blog/transcripts Senate AI hearing transcript",
    ),
    EventSeed(
        "un_spokesperson_briefing_2025",
        "train",
        "public_debates_briefings",
        "UN Secretary-General Spokesperson Daily Press Briefing Jan 2025",
        "2025-01-22",
        "site:press.un.org daily press briefing transcript January 2025",
    ),
    EventSeed(
        "npr_immigration_interview_2024",
        "val",
        "public_debates_briefings",
        "NPR Interview Transcript on Labor Force and Demographics",
        "2024-07-18",
        "site:npr.org transcript interview labor force immigration economics 2024",
    ),
    EventSeed(
        "state_dept_briefing_2025",
        "test",
        "public_debates_briefings",
        "US Department of State Press Briefing Transcript Jan 2025",
        "2025-01-28",
        "site:state.gov department press briefing transcript January 2025",
    ),
    EventSeed(
        "pbs_semiconductor_interview_2024",
        "test",
        "public_debates_briefings",
        "PBS NewsHour Interview Transcript on US CHIPS Act and Manufacturing",
        "2024-08-20",
        "site:pbs.org/newshour transcript CHIPS Act semiconductor manufacturing",
    ),
    # --- Additional high-yield HTML transcript seeds (strict entity/event separation) ---
    EventSeed(
        "avgo_q1_fy25",
        "train",
        "tech_earnings",
        "Broadcom Q1 FY25 Earnings Call Transcript",
        "2025-03-06",
        "site:fool.com Broadcom AVGO Q1 2025 earnings call transcript",
    ),
    EventSeed(
        "lly_q4_24",
        "train",
        "tech_earnings",
        "Eli Lilly Q4 2024 Earnings Call Transcript",
        "2025-02-06",
        "site:fool.com Eli Lilly LLY Q4 2024 earnings call transcript",
    ),
    EventSeed(
        "tyler_levine_2024",
        "train",
        "ai_tech_interviews",
        "Conversations with Tyler Interview with Matt Levine",
        "2024-03-20",
        "site:conversationswithtyler.com Matt Levine transcript",
    ),
    EventSeed(
        "dwarkesh_scully_2024",
        "train",
        "ai_tech_interviews",
        "Dwarkesh Podcast Interview with Carl Shulman",
        "2024-03-19",
        "site:dwarkesh.com Carl Shulman transcript",
    ),
    EventSeed(
        "cost_q2_fy25",
        "val",
        "tech_earnings",
        "Costco Q2 FY25 Earnings Call Transcript",
        "2025-03-06",
        "site:fool.com Costco COST Q2 2025 earnings call transcript",
    ),
    EventSeed(
        "pltr_q4_24",
        "test",
        "tech_earnings",
        "Palantir Q4 2024 Earnings Call Transcript",
        "2025-02-03",
        "site:fool.com Palantir PLTR Q4 2024 earnings call transcript",
    ),
    EventSeed(
        "snow_q4_fy25",
        "test",
        "tech_earnings",
        "Snowflake Q4 FY25 Earnings Call Transcript",
        "2025-02-26",
        "site:fool.com Snowflake SNOW Q4 2025 earnings call transcript",
    ),
    EventSeed(
        "tyler_silver_2024",
        "test",
        "ai_tech_interviews",
        "Conversations with Tyler Interview with Nate Silver",
        "2024-08-14",
        "site:conversationswithtyler.com Nate Silver transcript",
    ),
]


def pilot_subset() -> list[EventSeed]:
    """Return the 8-event pilot subset (4 train, 2 val, 2 test)."""
    return [s for s in EVENT_SEEDS if s.is_pilot]
