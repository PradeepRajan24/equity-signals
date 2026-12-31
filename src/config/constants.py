"""Market constants for Indian equities (NSE/BSE)."""

from zoneinfo import ZoneInfo

# Timezone
IST = ZoneInfo("Asia/Kolkata")

# Market hours (IST)
MARKET_OPEN_HOUR = 9
MARKET_OPEN_MINUTE = 15
MARKET_CLOSE_HOUR = 15
MARKET_CLOSE_MINUTE = 30

# Exchanges
NSE = "NSE"
BSE = "BSE"
EXCHANGES = (NSE, BSE)

# Timeframes (in minutes, for candle aggregation)
TIMEFRAME_1M = 1
TIMEFRAME_5M = 5
TIMEFRAME_15M = 15
TIMEFRAME_1H = 60
TIMEFRAME_1D = 1440  # 390 trading minutes per day, stored as 1440 for daily

TIMEFRAMES = (TIMEFRAME_1M, TIMEFRAME_5M, TIMEFRAME_15M, TIMEFRAME_1H, TIMEFRAME_1D)
TIMEFRAME_LABELS = {
    TIMEFRAME_1M: "1m",
    TIMEFRAME_5M: "5m",
    TIMEFRAME_15M: "15m",
    TIMEFRAME_1H: "1h",
    TIMEFRAME_1D: "1d",
}

# NSE circuit breaker limits (percentage moves that trigger trading halts)
CIRCUIT_BREAKER_LEVELS = (5.0, 10.0, 20.0)

# Volume profile
VOLUME_PROFILE_BINS = 50
VOLUME_PROFILE_HVN_COUNT = 3  # Number of high volume nodes to track
VOLUME_PROFILE_LVN_COUNT = 3  # Number of low volume nodes to track

# Indicator defaults
FVG_MIN_GAP_PCT = 0.001          # Minimum gap size as fraction of price to qualify as FVG (0.1%)
VWAP_SLOPE_LOOKBACK = 5          # Bars for VWAP slope calculation
LIQUIDITY_SWEEP_LOOKBACK = 20    # Bars to look back for swing high/low
LIQUIDITY_SWEEP_REVERSAL_BARS = 5  # Bars within which reversal must occur

# Kite rate limits
KITE_HISTORICAL_REQUESTS_PER_SECOND = 3
KITE_MAX_INSTRUMENTS_PER_SUBSCRIBE = 3000

# OHLCV column names (canonical)
COL_TIMESTAMP = "timestamp"
COL_OPEN = "open"
COL_HIGH = "high"
COL_LOW = "low"
COL_CLOSE = "close"
COL_VOLUME = "volume"
COL_SYMBOL = "symbol"
COL_EXCHANGE = "exchange"
COL_TIMEFRAME = "timeframe"

# NSE trading holidays 2024-2025 (add more as needed)
NSE_HOLIDAYS_2024 = {
    "2024-01-26",  # Republic Day
    "2024-03-25",  # Holi
    "2024-04-14",  # Dr. Ambedkar Jayanti / Good Friday (market-specific)
    "2024-04-17",  # Ram Navami
    "2024-04-21",  # Mahavir Jayanti
    "2024-05-23",  # Buddha Purnima
    "2024-06-17",  # Bakri Id
    "2024-07-17",  # Muharram
    "2024-08-15",  # Independence Day
    "2024-10-02",  # Gandhi Jayanti
    "2024-10-14",  # Dussehra
    "2024-11-01",  # Diwali - Laxmi Pujan
    "2024-11-15",  # Gurunanak Jayanti
    "2024-12-25",  # Christmas
}

NSE_HOLIDAYS_2025 = {
    "2025-01-26",  # Republic Day
    "2025-02-26",  # Mahashivratri
    "2025-03-14",  # Holi
    "2025-04-10",  # Shri Ram Navami
    "2025-04-14",  # Dr. Ambedkar Jayanti
    "2025-04-18",  # Good Friday
    "2025-05-01",  # Maharashtra Day
    "2025-08-15",  # Independence Day
    "2025-08-27",  # Ganesh Chaturthi
    "2025-10-02",  # Gandhi Jayanti
    "2025-10-02",  # Dussehra
    "2025-10-20",  # Diwali - Laxmi Pujan
    "2025-10-21",  # Diwali - Balipratipada
    "2025-11-05",  # Gurunanak Jayanti
    "2025-12-25",  # Christmas
}

NSE_HOLIDAYS = NSE_HOLIDAYS_2024 | NSE_HOLIDAYS_2025
