from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PACKAGE_ROOT.parent
DATA_ROOT = REPO_ROOT / "data_source"
GEODATA_ROOT = REPO_ROOT / "third_party_geodata"

STRATEGY_ROOT = DATA_ROOT / "EV_SupplyChain_Strategy"
SRC_ROOT = STRATEGY_ROOT / "src"

OUTPUT_ROOT = PACKAGE_ROOT / "outputs"
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

MF_MONTHLY_FILE = SRC_ROOT / "outputs_micro_fragmentation" / "mf_metrics_overall_monthly.csv"
VALUE_EDGE_FILE = SRC_ROOT / "历年逐月" / "country2country_segment_monthly_event_value.csv"
MASS_EDGE_FILE = SRC_ROOT / "历年逐月" / "country2country_segment_monthly_event_netwgt.csv"
VALUE_DWRC_FILE = SRC_ROOT / "outputs_dwrc" / "primaryValue" / "network_role_dwrc_shock_all_params.csv"
MASS_DWRC_FILE = SRC_ROOT / "outputs_dwrc" / "netWgt" / "network_role_dwrc_shock_all_params.csv"
WORLD_SHAPEFILE = GEODATA_ROOT / "ne_110m_admin_0_countries" / "ne_110m_admin_0_countries.shp"
