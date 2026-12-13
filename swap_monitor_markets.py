"""Market conventions and QuantLib pricing for the forward swap monitor."""
from dataclasses import dataclass

import QuantLib as ql

from eur_forward_basis_monitor import TEMPLATES as EUR_TICKER_TEMPLATES
from sofr_forward_curve import build_curve as build_sofr_curve, forward_rate as sofr_forward_rate
from sofr_forward_curve import forward_start_date

PILLARS = (*range(1, 11), 15, 20)


@dataclass(frozen=True)
class Market:
    key: str
    name: str
    ticker_template: str
    timezone: str
    calendar: ql.Calendar
    index_type: type
    day_count: ql.DayCounter
    spot_days: int
    payment_lag: int
    convention: str
    discount_market: str | None = None

    @property
    def tickers(self):
        own = [self.ticker_template.format(n=n) for n in PILLARS]
        return own + MARKETS[self.discount_market].tickers if self.discount_market else own

    @property
    def model(self):
        return f'{self.name} / PiecewiseLinearZero / v1 / QuantLib {ql.__version__}'

    @property
    def file_prefix(self):
        return {'eur3m': 'EURIBOR_3M', 'eur6m': 'EURIBOR_6M'}.get(self.key, self.key.upper())


MARKETS = {
    'sofr': Market('sofr', 'USD SOFR', 'USOSFR{n} Curncy', 'America/New_York',
                   ql.UnitedStates(ql.UnitedStates.GovernmentBond), ql.Sofr, ql.Actual360(), 2, 2,
                   'US Government Bond calendar, T+2 spot, annual ACT/360 fixed payments and a two-business-day payment lag.'),
    'estr': Market('estr', '€STR', EUR_TICKER_TEMPLATES['estr'], 'Europe/Paris',
                   ql.TARGET(), ql.Estr, ql.Actual360(), 2, 2,
                   'TARGET calendar, T+2 spot, annual ACT/360 fixed payments and a two-business-day payment lag.'),
    'eur3m': Market('eur3m', 'Euribor 3M', EUR_TICKER_TEMPLATES['eur3m'], 'Europe/Paris',
                    ql.TARGET(), ql.Euribor3M, ql.Thirty360(ql.Thirty360.BondBasis), 2, 0,
                    'TARGET calendar, T+2 spot, annual 30/360 fixed payments, quarterly ACT/360 resets and €STR discounting.',
                    discount_market='estr'),
    'eur6m': Market('eur6m', 'Euribor 6M', EUR_TICKER_TEMPLATES['eur6m'], 'Europe/Paris',
                    ql.TARGET(), ql.Euribor6M, ql.Thirty360(ql.Thirty360.BondBasis), 2, 0,
                    'TARGET calendar, T+2 spot, annual 30/360 fixed payments, semiannual ACT/360 resets and €STR discounting.',
                    discount_market='estr'),
    'tonar': Market('tonar', 'JPY TONAR', 'JYSO{n} Curncy', 'Asia/Tokyo',
                    ql.Japan(), ql.Tonar, ql.Actual365Fixed(), 2, 2,
                    'Tokyo calendar, T+2 spot, annual ACT/365F fixed payments and a two-business-day payment lag.'),
    'sonia': Market('sonia', 'GBP SONIA', 'BPSWS{n} Curncy', 'Europe/London',
                    ql.UnitedKingdom(ql.UnitedKingdom.Settlement), ql.Sonia, ql.Actual365Fixed(), 0, 0,
                    'London settlement calendar, T+0 spot, annual ACT/365F fixed payments and same-day payment.'),
}


def build_market_curve(market, asof, quotes, discount=ql.YieldTermStructureHandle()):
    index = market.index_type()
    helpers = []
    for tenor, value in zip(PILLARS, quotes):
        term = ql.Period(tenor, ql.Years)
        quote = ql.QuoteHandle(ql.SimpleQuote(value / 100))
        if market.discount_market:
            helper = ql.SwapRateHelper(
                quote, term, market.calendar, ql.Annual, ql.ModifiedFollowing, market.day_count,
                index, ql.QuoteHandle(), ql.Period(0, ql.Days), discount,
                market.spot_days, ql.Pillar.LastRelevantDate, ql.Date(), False,
            )
        else:
            helper = ql.OISRateHelper(
                market.spot_days, term, quote, index, discount, True, market.payment_lag,
                ql.ModifiedFollowing, ql.Annual, market.calendar, endOfMonth=False,
                fixedDayCount=market.day_count,
            )
        helpers.append(helper)
    curve = ql.PiecewiseLinearZero(asof, helpers, ql.Actual365Fixed())
    curve.discount(curve.maxDate())
    for tenor, value, helper in zip(PILLARS, quotes, helpers):
        error_bp = abs(helper.impliedQuote() * 100 - value) * 100
        if error_bp > 1e-5:
            raise ValueError(f'{market.name} {tenor}Y repricing error of {error_bp:.6f} bp on {asof.ISO()}')
    curve.enableExtrapolation()
    return curve


def make_forward_swap(market, term, start, projection):
    index = market.index_type(projection)
    if market.discount_market:
        return ql.MakeVanillaSwap(
            term, index, 0.0, ql.Period(0, ql.Days), effectiveDate=start,
            fixedLegTenor=ql.Period(1, ql.Years), fixedLegDayCount=market.day_count,
            fixedLegCalendar=market.calendar, floatingLegCalendar=market.calendar,
            fixedLegConvention=ql.ModifiedFollowing, floatingLegConvention=ql.ModifiedFollowing,
            fixedLegTerminationDateConvention=ql.ModifiedFollowing,
            floatingLegTerminationDateConvention=ql.ModifiedFollowing,
            fixedLegEndOfMonth=False, floatingLegEndOfMonth=False,
        )
    return ql.MakeOIS(
        term, index, 0.0, effectiveDate=start, paymentCalendar=market.calendar,
        endOfMonth=False, paymentFrequency=ql.Annual, paymentLag=market.payment_lag,
        paymentAdjustmentConvention=ql.ModifiedFollowing, fixedLegDayCount=market.day_count,
        telescopicValueDates=True,
    )


def price_forward_swaps(market, asof, quotes, structures):
    if market.key == 'sofr':
        rows = [dict(tenor_years=tenor, lch_rate_pct=value, basis_bps=0.0)
                for tenor, value in zip(PILLARS, quotes)]
        curve, _ = build_sofr_curve(rows, 'LCH', asof, curve_type=ql.PiecewiseLinearZero)
        curve.enableExtrapolation()
        return [sofr_forward_rate(curve, asof, start, tenor, allow_extrapolation=True)[0] * 100
                for start, tenor in structures]

    ql.Settings.instance().evaluationDate = asof
    if market.discount_market:
        discount_market = MARKETS[market.discount_market]
        ois_curve = build_market_curve(discount_market, asof, quotes[len(PILLARS):])
        discount = ql.YieldTermStructureHandle(ois_curve)
        curve = build_market_curve(market, asof, quotes[:len(PILLARS)], discount)
    else:
        curve = build_market_curve(market, asof, quotes)
        discount = ql.YieldTermStructureHandle(curve)
    projection = ql.YieldTermStructureHandle(curve)
    engine = ql.DiscountingSwapEngine(discount)
    spot = market.calendar.advance(asof, market.spot_days, ql.Days)
    rates = []
    for start, tenor in structures:
        effective = forward_start_date(market.calendar, spot, start)
        swap = make_forward_swap(market, ql.Period(tenor, ql.Years), effective, projection)
        swap.setPricingEngine(engine)
        rates.append(swap.fairRate() * 100)
    return rates
