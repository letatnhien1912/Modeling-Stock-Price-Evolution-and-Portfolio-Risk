
*This is my assigned project in Risk Analysis course, in Business Intelligence master's programme at Dalarna University, Sweden.*

## **1. Problem Introduction**

This report combines **Problem 1** and **Problem 2** to analyze and compare two approaches for modeling stock price evolution and portfolio risk:

* **Problem 1:** A baseline *constant-variance Monte Carlo simulation* assuming i.i.d. normal log-returns.
* **Problem 2:** An advanced *time-varying volatility simulation* using **J.P. Morgan’s RiskMetrics** model to incorporate volatility clustering.

The study evaluates a diversified investment portfolio consisting of **Intel Corporation (INTC)** and **SSAB AB (SSAB-A.ST)** from **January 2021 to June 2025**, with an initial investment of **$1,000 (50/50 split)**.
The main objectives are to:

* Estimate expected growth and volatility,
* Quantify downside risk using **Value at Risk (VaR)**,
* Compare model outputs with actual outcomes, and
* Evaluate how time-varying volatility improves upon the constant-variance model.

---

## **2. Common Methodological Foundations**

Both problems follow a similar computational structure:

1. **Extract** and align market data (Intel & SSAB, Jan 2011 – Jun 2025) & **Convert** SSAB prices to USD using daily SEK/USD exchange rates.
2. **Compute** daily log-returns: 
   $$R_t = \log\left(\frac{X_t}{X_{t-1}}\right)$$

3. **Estimate** mean ($\mu$) and variance ($\sigma^2$) of log-returns using **Maximum Likelihood Estimation (MLE)**.
4. **Simulate** 4.5 years (≈1134 trading days) of future prices using stochastic processes (with constant variance for Problem 1 and J.P. Morgan’s RiskMetrics for Problem 2).
5. **Perform Monte Carlo simulations** (10,000 iterations) to obtain distributions of ending prices and portfolio value.
6. **Derive Value at Risk (VaR)** (Problem 2)
7. **Compare** simulated vs actual outcomes.

---
## **3. Step-by-Step Description and Results**

### **3.1 Extract Data**
Daily closing prices were extracted for Intel (USD) and SSAB A (SEK) from Yahoo Finance between **2011-01-01 and 2025-06-30**.

For comparability, SSAB prices were converted into USD using daily SEK/USD exchange rates. The merged dataset ensured aligned trading days and consistent currency values. The data were split into two subsets:
- Historical (for parameter estimation): before 2021-01-01
- To-trade (for simulation validation): from 2021-01-01 onwards.

The SSAB conversion introduces an additional stochastic component — exchange-rate volatility, which partially explains why SSAB simulations later show heavier variance than Intel. Dividing the dataset ensures that model parameters are out-of-sample validated, making the forecast process more realistic and reducing look-ahead bias.

**Key code function**:
```
def fetch_ticker_data(ticker_symbol, start_date, end_date):
    """
    Fetch ticker data from Yahoo Finance
    """
    ticker = yf.Ticker(ticker_symbol)
    hist = ticker.history(start=start_date, end=end_date)
    hist.index = hist.index.tz_localize(None)
    return hist
```
---

### **3.2 Calculate Log-Returns**

Log-returns were computed as:

$$R_t = \log\left(\frac{X_t}{X_{t-1}}\right)$$

This transformation stabilizes variance and normalizes the return distribution.
The sample mean ($\mu$) and variance ($\sigma^2$) of log-returns were calculated to summarize the historical behavior of each asset.

**Key code function**:
```
def compute_log_returns(hist):
    """Compute log-return on tinker historical data"""
    log_returns = pd.DataFrame()
    log_returns['Log Returns'] = np.log(hist['Close'] /
                                    hist['Close'].shift(1))
    log_returns.dropna(inplace=True)
    return log_returns
```

![alt text](imgs/p2_log_returns.png "Daily Log-Returns of Intel and SSAB")

**Inference:**
<br>For Intel and SSAB, variance differences already indicated that SSAB is the riskier asset, likely due to smaller market capitalization and currency sensitivity.

---

### **3.3 Use MLE to Estimate Parameters**

Using the assumption that log-returns follow a normal distribution, the MLE estimators for the mean and variance are:

$$
\hat{\mu} = \bar{R} = \frac{1}{n}\sum_{t=1}^nR_t, \quad
\hat{\sigma}^2 = \frac{1}{n}\sum_{t=1}^n (R_t - \bar{R})^2
$$

These estimates serve as inputs for the next step’s stochastic simulation.

**Key code function**:
```
def mle_normal_params(log_returns):
    """
    MLE of normal distribution
    """
    mean = log_returns['Log Returns'].mean()
    var = log_returns['Log Returns'].var(ddof=0)
    std = pow(var, 0.5)
    return mean, var, std
```

**Output:**
| Stock |      Mean | Variance | Standard Deviation |
|------:|----------:|---------:|-------------------:|
| Intel |  0.000467 | 0.000329 |           0.018148 |
|  SSAB | -0.000436 | 0.000715 |           0.026747 |

![Alt text](imgs/p1_log_returns_normal.png "Log Returns Density vs Normal Distribution")

**Inference:**
- Intel’s positive mean reflects a slight upward drift over the decade, whereas SSAB’s negative mean shows long-term stagnation or cyclical performance. The variance of SSAB returns is more than double that of Intel, consistent with the earlier discussion on foreign-exchange risk.
- KDE plots confirmed that both datasets approximately follow normal distributions.

---
### **3.4 Simulate Daily Share Prices**

#### **3.4.1 Problem 1 — Simulate Daily Share Prices with Constant Variance Simulation**

The first problem uses a **constant-variance, normal-return model**:

$$X_t = X_{t-1} \times e^{R_t}, \quad R_t \sim \mathcal{N}(\mu, \sigma^2)$$

Each trading day’s log-return is drawn independently from the estimated normal distribution. This approach assumes that variance remains constant over time.

**Key code function**:
```
def simulate_share_prices(starting_price, mean, std, days=252*4.5,
                         seed=None):
    """
    Simulate 4.5 years of share prices based on normal distribution
    """
    if seed is not None:
        np.random.seed(seed)
    simulated_returns = np.random.normal(mean, std, size=int(days))
    simulated_prices = [starting_price]
    for r in simulated_returns:
        next_price = simulated_prices[-1] * np.exp(r)
        simulated_prices.append(next_price)
    return simulated_prices
```
**Description:**
- `starting_price` represents the stock price on the first trading day of 2021.
- Daily returns are generated randomly from a normal distribution defined by the estimated mean ($\mu$) and standard deviation ($\sigma$).
- 	Each subsequent day’s price is calculated as: $X_t = X_{t-1} \times e^{R_t}$
- The function uses a fixed random seed to ensure reproducibility of the simulation results.

![Simulated Share Prices](imgs/p1_simulation.png)

**Inference:**
- **Intel:** This divergence indicates an upward drift bias in the model—caused by using the long-run historical mean return $(\mu>0)$ estimated from a bullish decade (2011–2020).
- **SSAB:** The model fails to capture the cyclical recovery and higher-volatility bursts in the real market and foreign-exchange environment.
- **Portfolio:** The simulated portfolio still mirrors the general market trend, demonstrating that diversification dampens individual-asset errors.

#### **3.4.2 Problem 2 — Simulate Daily Share Prices with Time-Varying Volatility Simulation (JP Morgan's RiskMetrics)**

The **J.P. Morgan's RiskMetrics** model was used to update daily variance dynamically:

$$\sigma_t^2 = \lambda \sigma_{t-1}^2 + (1 - \lambda)R_{t-1}^2$$
with a decay factor ($\lambda = 0.94$).

A custom simulation function (`morgan_var_log_return`) was implemented to evolve prices through time.
At each step, a random log-return $(R_t \sim \mathcal{N}(\mu, \sigma_{t-1}^2))$ is drawn, price is updated as ($X_t = X_{t-1} e^{R_t}$), and variance is adjusted recursively. Each call to the function generates a unique random path, ensuring variability across simulations.

```
def morgan_var_log_return(starting_price, mean_log_return,
                        initial_var, days=252*4.5, rng=None):
    """
    Compute log returns and variance of log returns
    """
    # Initialize independent RNG if not provided
    if rng is None:
        rng = np.random.default_rng()

    # Initialize the first day data
    prices = [starting_price]
    log_returns = [rng.normal(mean_log_return, np.sqrt(initial_var))]
    variances = [initial_var]

    # Simulate from the second day
    for t in range(1, int(days)):
        r_t = rng.normal(mean_log_return, np.sqrt(variances[t-1]))
        x_t = prices[t-1] * np.exp(r_t)
        var_t = 0.94 * variances[t-1] + 0.06 * log_returns[t-1]**2

        log_returns.append(r_t)
        prices.append(x_t)
        variances.append(var_t)

    return pd.DataFrame({
        'Log Returns': log_returns,
        'Prices': prices,
        'Variances': variances
    })
```

![alt text](imgs/p2_simulation.png "Simulated vs Actual Prices and Porfolio Value")

**Inference:**
<br>This structure captures volatility persistence, allowing shocks in returns to have prolonged effects on future variance. However, since the model assumes normal innovations, extreme market events are understated.

When comparing simulated with actual prices, Intel’s simulated path shows a persistent upward bias, whereas SSAB’s path underestimates volatility and recovery. This mismatch arises because:

- Drift ($\mu$) is estimated from a historical regime that may not persist post-2021.
- Volatility decay ($\lambda = 0.94$) smooths short-term shocks, producing overly stable trajectories.
- Real market behavior exhibits asymmetric volatility and mean reversion, not captured by Gaussian simulation.

Despite these limitations, the J.P. Morgan’s RiskMetrics model effectively demonstrates how volatility clustering can propagate through simulated price paths.

---
### **3.5 Monte Carlo Simulation for Ending Prices**
10,000 Monte Carlo simulations were run for both Intel and SSAB to generate a distribution of possible ending prices and portfolio value in **June 2025**.

**Key code function**:
```
def ending_prices_simulation(starting_price, mean, std,
                    num_simulations=10000, days=252*4.5):
    """
    Simulate ending prices for a given number of simulations
    """
    ending_prices = []
    for _ in tqdm(range(num_simulations), ncols=100):
        simulated_prices = simulate_share_prices(starting_price,
                            mean, std, days)
        ending_prices.append(simulated_prices[-1])
    return ending_prices
```

#### **3.5.1 Problem 1 — Simulation Ending Prices with Constant Variance Simulation**

|       |    Intel |     SSAB | Portfolio |
|------:|---------:|---------:|----------:|
| count | 10000.00 | 10000.00 |  10000.00 |
|  mean |    91.96 |     2.41 |   1486.58 |
|  std  |    61.27 |     2.65 |    852.07 |
|  min  |     7.54 |     0.07 |    154.05 |
|  25%  |    50.34 |     0.87 |    902.48 |
|  50%  |    76.82 |     1.61 |   1295.58 |
|  75%  |   115.26 |     2.98 |   1833.45 |
|  max  |   669.66 |    44.63 |   9809.14 |

![Ending Prices and Value](imgs/p1_ending_prices.png)

**Inference:**
- The long right tail shows that extreme positive outcomes are possible, but with very low probability.
- The 95% confidence interval reflects an asymmetrical risk–reward structure: downside losses are limited, but upside gains, though rare, can be large.

#### **3.5.2 Problem 2 — Simulation Ending Prices with Time-Varying Volatility Simulation (J.P. Morgan’s RiskMetrics)**

|       |        Intel |          SSAB | Portfolio Value |
|------:|-------------:|--------------:|----------------:|
| count | 1.000000e+04 |  10000.000000 |    1.000000e+04 |
|  mean | 3.717343e+02 |     50.764535 |    1.389157e+04 |
|  std  | 1.826307e+04 |   4173.737866 |    8.271580e+05 |
|  min  | 4.366583e-06 |      0.000036 |    5.825052e+01 |
|  25%  | 5.909510e+01 |      1.094824 |    9.613860e+02 |
|  50%  | 7.546360e+01 |      1.607940 |    1.195374e+03 |
|  75%  | 9.677054e+01 |      2.311687 |    1.529081e+03 |
|  max  | 1.571093e+06 | 416099.153882 |    7.993681e+07 |

![alt text](imgs/p2_ending_prices.png "Simulated ending prices distribution")
***The charts are clipped at 99.5th quantile to not be influenced by outliers.*
<br>***The mean is too large that it gets out of the visible range so we do not plot it.*

#### **Inference:**
- The mean is much larger than the median, confirming the presence of right-skewed distributions with large outliers.

---

### **3.6 Value at Risk (VaR)** (problem 2)

The **90% VaR** was estimated from the simulated distribution of portfolio values:

$$\text{VaR}_{0.9} = V_0 - Q_{0.10}(V_T)$$

where $Q_{0.10}(V_T)$ is the 10th percentile of simulated portfolio values. This represents the potential loss that the portfolio will not exceed with 90% confidence.

$$V_0=1000, \qquad Q_{0.10}(V_T)=770.3636$$

$$\text{VaR}_{0.9} = 1000 - 770.3636 = 229.6364 \space \text{(USD)}$$

The portfolio has a **229.64 USD** potential loss (~22.9% on initial value) with 10% probability, indicating moderate downside risk. This measure captures both individual asset volatilities and diversification effects.

Intel contributes more to upward bias (overperformance in simulations), while SSAB contributes to tail thickness.

---

### **3.7 Compare the Simulated with the Actual Results**
#### **3.7.1 Problem 1 — Compare the Constant Variance Simulation with the Actual Results**
|                              |              Stock |              Intel |               SSAB |
|-----------------------------:|-------------------:|-------------------:|-------------------:|
|        Starting Value        |                500 |                500 |               1000 |
|        Starting Price        |               44.9 |                2.6 |                    |
|            Shares            |              11.14 |             192.11 |                    |
|     Expected Ending Price    |              91.96 |               2.41 |                    |
| Expected Ending Price 95% CI |     (23.0, 251.67) |       (0.27, 9.58) |                    |
|      Actual Ending Price     |              22.69 |               5.96 |                    |
|     Expected Ending Value    |            1023.99 |             462.98 |            1486.58 |
| Expected Ending Value 95% CI |  (256.11, 2802.38) |   (51.87, 1840.39) |  (466.72, 3669.99) |
|        Expected Profit       |             523.99 |             -37.02 |             486.58 |
|    Expected Profit 95% CI    | (-243.89, 2302.38) | (-448.13, 1340.39) | (-533.28, 2669.99) |
|      Actual Ending Value     |             252.66 |            1144.96 |            1397.62 |
|         Actual Profit        |            -247.34 |             644.96 |             397.62 |

**Inference:**
- **Intel**: The simulation estimated an expected ending price of $91.96, with a 95% confidence interval (23.0 – 251.7). The actual ending price, however, was only $22.69 — well below even the lower bound of the simulated range. Consequently, the actual profit was –$247.34, compared with the expected profit of +$523.99.
- **SSAB**: the model predicted an expected ending price of $2.41 (95% CI = 0.27 – 9.58), while the actual ending price was $5.96 — well above the expected value. The expected profit was –$37.02, but the actual profit turned out to be +$644.96.
- The portfolio’s expected ending value was $1,486.58, close to the actual value of $1,397.62. So, while the model mispredicted each stock individually, the diversification effect helped offset errors — Intel’s overestimation was balanced by SSAB’s underestimation.
- The simulation model does not successfully provide an expected growth trajectory. However, it quantifies the uncertainty of outcomes.

#### **3.7.2 Problem 2 — Compare the Time-Varying Volatility Simulation (J.P. Morgan’s RiskMetrics) with the Actual Results**
|                              |   Stock |   Intel |     SSAB |
|-----------------------------:|--------:|--------:|---------:|
|        Starting Value        |  500.00 |  500.00 |  1000.00 |
|        Starting Price        |   44.90 |    2.60 |          |
|            Shares            |   11.14 |  192.11 |          |
|     Expected Ending Price    |  371.73 |   50.76 |          |
|      Median Ending Price     |   75.46 |    1.61 |          |
| Ending Price 10th Percentile |   44.02 |    0.69 |          |
|      Actual Ending Price     |   22.69 |    5.96 |          |
|     Expected Ending Value    | 4139.31 | 9752.26 | 13891.56 |
|      Median Ending Value     |  840.30 |  308.90 |  1195.37 |
|     Value 10th Percentile    |  490.16 |  131.99 |   770.36 |
|      Actual Ending Value     |  252.66 | 1145.61 |  1398.27 |
|        Expected Profit       | 3639.31 | 9252.26 | 12891.56 |
|         Median Profit        |  340.30 | -191.10 |   195.37 |
|         Actual Profit        | -247.34 |  645.61 |   398.27 |
|       Value at Risk 90%      |    9.84 |  368.01 |   229.64 |

#### **Inference:**

- **Intel**: 
    - The model predicted an expected ending price of $371.73, far above the actual ending price of $22.69. 
    - The median simulated price ($75.46) was closer to reality but still much higher — showing that the model’s average drift from historical data created an upward bias. 
- **SSAB**: 
    - SSAB’s simulation shows an expected ending price of $50.76, while the actual price was $5.96.
    - The median simulated price ($1.61) and 10th percentile ($0.69) suggest that the simulation captured the possibility of very low outcomes, even if the mean was inflated by rare extreme values.
- **Portfolio**: Despite offsetting biases, the portfolio simulation produced a realistic risk–return balance, showing the value of diversification. Intel’s optimistic bias and SSAB’s volatility partly offset each other, producing a more balanced total portfolio outcome.

  
---
## **4. Comparative Analysis: Problem 1 vs Problem 2**

| Feature                 | Problem 1: Constant Variance | Problem 2: J.P. Morgan’s RiskMetrics    |
| ----------------------- | ---------------------------- | ------------------------------ |
| Volatility behavior     | Constant (homoscedastic)     | Time-varying (heteroscedastic) |
| Innovation distribution | Normal, i.i.d.               | Normal, conditional variance   |
| Model realism           | Simple and stable            | Captures volatility clustering |
| Sensitivity to shocks   | None                         | Moderate (depends on λ)        |
| Tail risk capture       | Poor                         | Improved, but still thin tails |
| Intel prediction        | Overestimated                | Overestimated                  |
| SSAB prediction         | Underestimated               | Slightly improved but smoother |
| Portfolio VaR           | Not computed                 | 229.6 USD (22.9%)              |
| Interpretability        | High                         | Moderate                       |
| Practical application   | Teaching baseline            | Risk analysis, VaR estimation  |

**Inference:**

* The **J.P. Morgan’s RiskMetrics model (Problem 2)** adds realism through adaptive volatility, aligning better with financial theory.
* The **constant-variance model (Problem 1)** is computationally simpler but fails to represent real-world heteroskedasticity.
* Both models highlight the sensitivity of Monte Carlo forecasts to small parameter changes, reinforcing that such models serve best as **risk quantification tools**, not as deterministic predictors.

---

## **5. Discussion and Conclusion**

Both models successfully demonstrated core principles of **quantitative risk analysis**:

1.	**Monte Carlo simulation** helps us see the full range of possible future outcomes, not just one expected value.
2.	**Normality assumption limitations:** Real markets have more extreme events and stronger short-term links between prices than the model predicts, making actual risks higher than simulated ones.
3.	**Volatility dynamics matter:** The J.P. Morgan RiskMetrics model tracks real market movements better because it allows volatility to change over time, though it still misses some extreme events.
4.	**Diversification effect:** Combining Intel and SSAB into one portfolio reduces overall risk and creates a smoother performance, proving the benefit of spreading investments.
