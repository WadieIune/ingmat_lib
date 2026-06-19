"""Herramientas de valoracion de derivados."""

from .payoffs import (
    arbitrary_piecewise_payoff,
    call_payoff,
    covered_call,
    forward_payoff,
    future_long_long_put,
    future_long_short_call,
    future_short_long_call,
    future_short_short_put,
    option_payoff,
    profit_loss,
    protective_put,
    put_payoff,
)
from .strategies import (
    intrinsic_value,
    time_value,
    moneyness_label,
    covered_call_future,
    opposite_covered_call_future,
    protective_put_long_future,
    protective_put_short_future,
    synthetic_forward_from_options,
    put_call_parity_residual,
    strategy_table,
)
from .black_scholes import (
    bs_cash_binary,
    bs_delta,
    bs_gamma,
    bs_price,
    bs_rho,
    bs_theta,
    bs_vega,
    norm_cdf,
    norm_cdf_simpson_approx,
    put_call_parity_call_from_put,
    put_call_parity_put_from_call,
)
from .binomial import (
    BinomialParameters,
    backward_induction_tree,
    binomial_asset_tree,
    binomial_european_formula,
    binomial_european_formula_ud,
    binomial_j_star_call,
    binomial_price,
    binomial_value_tree,
    build_recombining_tree,
    crr_parameters,
    hull_white_ud_from_returns,
    jarrow_rudd_parameters,
    risk_neutral_probability,
    root_delta,
    simulate_binomial_paths,
    terminal_asset_prices,
)
from .black import (
    bachelier_price,
    black76_price,
    caplet_black,
    floorlet_black,
    fra_value,
    fx_forward,
    fx_option_black,
    shifted_black_price,
)
from .implied import implied_volatility_bs, implied_volatility_black76
from .monte_carlo import correlated_normals, price_european_mc, simulate_normal_returns

from .heston import (
    HestonParameters,
    heston_characteristic_function,
    heston_price,
    heston_prices,
    heston_probabilities,
)
from .merton_jump import (
    MertonJumpParameters,
    merton_jump_characteristic_function,
    merton_jump_price,
    merton_jump_prices,
)
from .greeks import (
    Greeks,
    bs_greeks,
    finite_difference_greeks,
    numerical_delta,
    numerical_gamma,
    numerical_rho,
    numerical_theta,
    numerical_vega,
)
from .vol_smile import (
    SVIParameters,
    fit_svi_raw,
    forward_from_spot,
    implied_volatility_smile,
    interpolate_smile,
    log_moneyness_from_forward,
    smile_from_model_prices,
    svi_implied_volatility,
    svi_total_variance,
)

__all__ = [name for name in globals() if not name.startswith("_")]
