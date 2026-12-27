# Telematics Motor Insurance Pricing under Regulated Tariff Bands: A Claim-Frequency Study with an Indonesian Business Case

**Annisa Utama Berliana** · Technical report · version 2.0 · December 2026

---

## Abstract

Indonesian motor insurers price within tariff bands set by the regulator (OJK) using few rating factors, none of
which describes driving. We study what telematics adds to a motor tariff using 100,000 policies with claims
(So, Boucher & Valdez, 2021), and how raw 1 Hz sensor signals become rating variables using real trips from Quito
(POLIDriving). Because the portfolio was generated with SMOTE, all models are evaluated with five-fold
cross-validation grouped by 1,000 feature-space clusters, and differences are tested with a cluster bootstrap. A
Poisson GLM with traditional factors reaches an out-of-fold Gini of 0.27; adding telematics raises it to 0.56
(difference 0.29, 95 % CI 0.26-0.32). The proposed tariff (champion) excludes gender and credit score at a cost of
0.011 Gini; a LightGBM challenger on the same information adds 0.022 (CI 0.011-0.033). Implementation checks show
exact one-way fit on categorical factors but residual misfit on mileage and harsh braking, and a dislocation that
requires a phased introduction. Inside an example OJK band the premium can move only ±3.8 %, so the value of
telematics for an Indonesian insurer comes mainly from risk selection, loss prevention and underwriting. Raw-data
rates in Quito (26-36 harsh brakes per 1,000 km against a portfolio median of 3.7) show that event thresholds and
relativities must be recalibrated locally. On 678,013 real French motor policies (freMTPL2) the same pipeline gives a
calibrated GLM (Gini 0.29) and a challenger lead (+0.057) that does not depend on the split design, which confirms that
the large random-split gap on the synthetic portfolio is a SMOTE artefact. No Indonesian claims data is public: the
Indonesian results are scenarios that apply the study's relative risks to published Indonesian market figures, and
Section 2.5 states which data supports each result.

---

## 1. Introduction

Motor insurance in Indonesia is one of the largest general-insurance lines (about Rp 20 trillion of premium in 2024,
AAUI), with a claims ratio of about 40 % in the first three quarters of 2025. Premium rates are bounded by OJK
(SEOJK 6/SEOJK.05/2017) per vehicle category and region (*wilayah*). Within those bounds, tariffs use vehicle and
sum-insured information; none of it measures how much or how well a car is driven.

The actuarial literature shows that telematics variables improve claim-frequency prediction beyond classical
factors (Verbelen, Antonio & Claeskens, 2018; Gao, Wang & Wüthrich, 2021), that near-miss events such as harsh braking
price risk (Guillen, Nielsen & Pérez-Marín, 2021), and that distance driven acts as a less-than-proportional exposure
(Boucher, Côté & Guillen, 2017). This report asks three questions for a pricing actuary:

1. How much does telematics improve the ranking and calibration of a motor tariff?
2. Can a transparent GLM, without gender or credit score, capture that value?
3. Under OJK tariff bands, where does the value of telematics come from?

## 2. Data

### 2.1 Policies and claims

The synthetic portfolio of So, Boucher & Valdez (2021) contains 100,000 policies generated from a Canadian
usage-based insurance book with SMOTE and a feed-forward network. It records exposure $e_i$ (in years), claim count
$N_i$, total claim amount, 10 traditional variables, 16 usage variables and 22 near-miss behaviour variables. In
total there are 86,024 policy-years and 4,494 claims. Of the claims, 408 have no recorded amount; they are used for
frequency and excluded from severity. For 140 very-low-mileage policies, rates per distance are extreme, so all
heavy-tailed counts and distances enter the models as $\log(1 + x)$.

### 2.2 Raw sensor trips

POLIDriving (Marcillo et al., 2024) provides 1 Hz OBD-II speed and GPS data from real drivers in Quito. Six trips from
four drivers (pinned to commit `b8037b4`) are used; the dataset's synthetic driver is excluded. These trips are used
only to demonstrate how rating variables are built, not to fit the tariff.

### 2.3 Real-claims benchmark

freMTPL2freq (CASdatasets; Noll, Salzmann & Wüthrich, 2018) contains 678,013 real French motor third-party liability
policies with 358,360 policy-years and 36,056 claims (frequency 10.1 %), rated on classical factors only: area, vehicle
power, age and brand, fuel, driver age, bonus-malus, population density and region. Following common practice, claim
counts are capped at 4 and exposure at one year. 38 % of policies share their exact rating profile with another
policy (largest group: 22), so cross-validation folds keep each profile together. The data has no telematics; it is
used to test the GLM, the challenger and the evaluation design on real claims.

### 2.4 Regional benchmarks

Indonesian motor claims data is not public; published Indonesian studies use confidential company data (e.g.
Gunawan, Faizal & Susyanto, 2024). Two real public portfolios from CASdatasets, pinned to one commit and checked by
SHA-256, cover the two gaps closest to Indonesia. Swedish motorcycle insurance (Wasa, 1994-1998; Ohlsson & Johansson,
2010) records partial casco cover (theft, fire and similar perils) for 62,436 policies with 693 claims after removing
2,074 records without exposure and 43 with an owner age below 16. Singapore motor insurance (1993; Frees & Valdez,
2008) records 7,483 policies with 523 claims and a No Claims Discount (NCD).

### 2.5 Evidence map

Each result is claimed only as far as its data allows. Table 1 lists, for every result, the data it rests on, whether
that data is real, and the market it comes from.

| Result | Data | Nature | Market |
|---|---|---|---|
| Value of telematics; size of each driving factor | So, Boucher & Valdez (2021) | Synthetic, generated from a real insurer's book | Canada |
| Same direction on real telematics portfolios | Verbelen et al. (2018); Guillen et al. (2021) | Real, published | Europe |
| GLM, challenger and evaluation design on real claims | freMTPL2 | Real | France |
| Rating variables from raw signals; local event rates | POLIDriving | Real trips, four drivers | Ecuador |
| Drivers of motorcycle and Southeast Asian claims | Wasa motorcycles; Singapore motor | Real | Sweden, Singapore |
| Market size, claims ratio, tariff band | AAUI; OJK (SEOJK 6/2017) | Real public figures | Indonesia |
| Claims ratio by risk quintile, Rupiah value, switching and coaching | Relative risk from the study applied to the figures above | Scenario | Indonesia |
| Indonesian relativities and event thresholds | Not publicly available | Requires insurer data | Indonesia |

Table: **Table 1.** Evidence behind each result.

The method and the direction of the effects are expected to transfer between markets; their levels are not, and
must be refitted on local claims (Section 7).

## 3. Methodology

### 3.1 From sensor signals to rating variables

A harsh brake (acceleration) is a speed change of at least 8 mph = 12.87 km/h within one second, the definition of
the portfolio's `brake_08miles` variable. Consecutive qualifying seconds count as one event. For a driver with $k$
events in $d$ km, the rate per 1,000 km has the exact (Garwood) 95 % interval

$$
\left[\ \frac{\chi^2_{0.025}(2k)}{2},\ \frac{\chi^2_{0.975}(2k+2)}{2}\ \right] \Big/ \frac{d}{1000}.
$$

Under limited-fluctuation credibility, a Poisson rate is known within $\pm p$ with probability $1-\alpha$ once
$n = (z_{1-\alpha/2}/p)^2$ events are expected, that is $n = (1.96/0.25)^2 \approx 61$ events for $\pm 25\,\%$. The
distance needed at event rate $r$ per km is $n / r$.

![**Figure 1.** Speed of one real 1 Hz trip (POLIDriving, driver alonso) with detected harsh brakes and accelerations.](../reports/figures/02_raw_trip_harsh_events.png)


### 3.2 Claim frequency

Claim counts follow a Poisson GLM with log link and exposure offset:

$$
N_i \sim \text{Poisson}(e_i \lambda_i), \qquad \log \mathbb{E}[N_i] = \log e_i + \beta_0 + \sum_j \beta_j x_{ij}.
$$

Three GLMs are compared:

| Model | Variables |
|---|---|
| Traditional | gender, marital status, car use, region, age band, car age, credit score, declared mileage, years without claims |
| Telematics | traditional + measured mileage, share of days driven, rush-hour and weekend shares, harsh braking and acceleration per mile |
| **Champion** | telematics without gender and credit score |

Table: **Table 2.** Specifications of the three Poisson GLMs.

For a variable entered as $\log(1+x)$, the relativity of value $x$ against a reference $x_0$ is
$\left((1+x)/(1+x_0)\right)^{\beta}$; doubling $x$ for large $x$ multiplies expected claims by about $2^{\beta}$. The
rating factor table reports categorical levels against the level with the most exposure, with 95 % intervals from the
coefficient covariance matrix.

The **challenger** is LightGBM with a Poisson objective, the same information as the champion, $\log e_i$ plus the
portfolio log-frequency as `init_score`, early stopping on 20 % of the training clusters, and a balance factor
$c = \sum_{v} N_v / \sum_{v} \hat\mu_v$ estimated on those validation policies so that total predicted claims equal
total observed claims (the balance property, Wüthrich & Merz, 2023). The GLM satisfies this property by construction.

### 3.3 Claim severity and pure premium

The mean claim amount follows a gamma GLM with log link and weights $N_i$, on classical factors (without gender and
credit score for the champion). Pure premium is $\hat\lambda_i \hat\mu_i$.

### 3.4 Evaluation

**Design.** SMOTE creates records by interpolating between real neighbours: 72 % of claimants have another claimant
as nearest neighbour (base rate 4 %). Policies are therefore assigned to 1,000 MiniBatch K-Means clusters on the
standardised numeric variables, and all models are evaluated out-of-fold with five-fold `GroupKFold` over clusters.

![**Figure 2.** Share of claimants whose nearest neighbour is also a claimant, against the 4 % base rate: the signature of SMOTE generation.](../reports/figures/01_smote_neighbourhoods.png)


**Metrics.** The exposure-weighted Poisson deviance of frequency $y_i = N_i / e_i$,

$$
D = \frac{\sum_i e_i \cdot 2\left[\,y_i \log\frac{y_i}{\hat\lambda_i} - (y_i - \hat\lambda_i)\right]}{\sum_i e_i},
$$

and the normalised Gini of the ordered Lorenz curve $L$ (cumulative share of claims against cumulative share of
exposure, policies sorted from lowest to highest prediction),

$$
G = \frac{1 - 2\int_0^1 L(u)\,du}{1 - 2\int_0^1 L^{*}(u)\,du},
$$

where $L^{*}$ sorts policies by their observed frequency. Calibration is checked as observed over expected claims by
prediction decile and by level of every rating factor (one-way A/E), and tariffs are compared with a double-lift
chart.

**Uncertainty.** Differences in Gini between two models are estimated with a cluster bootstrap: 300 resamples of the
1,000 clusters with replacement, percentile 95 % intervals. Likelihood-ratio tests are reported for gender but treated
as optimistic, because SMOTE records are not independent.

### 3.5 Implementation

For a move from the traditional to the champion tariff, the **off-balance factor** $k = \sum P^{\text{old}} / \sum P^{\text{new}}$
keeps total premium unchanged. With a cap $c$ on each customer's change, $k$ is solved numerically from

$$
\sum_i P^{\text{old}}_i \left(1 + \text{clip}\!\left(\frac{k P^{\text{new}}_i}{P^{\text{old}}_i} - 1,\ -c,\ c\right)\right) = \sum_i P^{\text{old}}_i ,
$$

so the cap holds exactly and the change remains revenue-neutral. We use $c = 25\,\%$.

### 3.6 Indonesian business case

The OJK band is taken as $[r_{\text{lo}}, r_{\text{hi}}] = [3.82\,\%, 4.20\,\%]$ of a Rp 200 million sum insured, one
published example. Losses are rescaled so that a flat mid-band tariff yields the market claims ratio of 40 %; only
relative risk from the source portfolio is used. A risk-based tariff inside the band charges

$$
r_i = r_{\text{lo}} + (r_{\text{hi}} - r_{\text{lo}})\, u_i ,
$$

where $u_i$ is the policy's percentile of predicted pure premium. In the adverse-selection scenario a competitor uses
this tariff while the incumbent charges mid-band; each customer who would pay less at the competitor moves with
probability $s \in \{10, 25, 50\}\,\%$. In the coaching scenario, harsh braking and acceleration rates of the riskiest
20 % fall by 10-30 %, and the champion GLM gives the change in expected claims.

## 4. Results

### 4.1 Value of telematics

| Model (out-of-fold) | Poisson deviance | Gini |
|---|---:|---:|
| GLM traditional | 0.3122 | 0.265 |
| LightGBM traditional | 0.3140 | 0.254 |
| LightGBM + usage | 0.2756 | 0.541 |
| LightGBM + usage + behaviour | 0.2639 | 0.581 |
| GLM telematics | 0.2712 | 0.558 |
| **GLM champion** | **0.2735** | **0.546** |
| LightGBM challenger | 0.2673 | 0.569 |

Table: **Table 3.** Out-of-fold Poisson deviance (lower is better) and normalised Gini (higher is better), mean over five cluster-grouped folds.

| Gini difference (cluster bootstrap) | Estimate | 95 % CI |
|---|---:|---:|
| Telematics GLM − traditional GLM | +0.293 | 0.263 to 0.323 |
| Champion − traditional GLM | +0.281 | 0.249 to 0.314 |
| Champion − telematics GLM (drop gender, credit score) | −0.011 | −0.016 to −0.007 |
| Challenger − champion | +0.022 | 0.011 to 0.033 |

Table: **Table 4.** Differences in out-of-fold Gini with cluster-bootstrap 95 % intervals (300 resamples of 1,000 clusters).

Gender is not significant in either GLM (likelihood-ratio p = 0.63 traditional, 0.40 telematics). On a random split
the challenger's lead over the champion is 0.125 Gini (0.659 against 0.534); on the grouped split it is 0.031, and a
nearest-neighbour score drops from AUC 0.84 to 0.63. The random split mainly rewards the flexible model for
recognising SMOTE neighbours.

![**Figure 3.** Ordered Lorenz curves of the traditional GLM and the champion (out-of-fold).](../reports/figures/06_lorenz_curves.png)


### 4.2 The champion tariff

Doubling harsh braking multiplies expected claims by 1.35, harsh acceleration by 1.10 and measured mileage by 1.74.
Driving on 75 % of days against the median 49 % multiplies them by 1.21. Against the median of 3.7 harsh brakes per
1,000 km, 16 brakes per 1,000 km give a relativity of 1.78 (CI 1.67-1.89). Observed over expected claims lies between
0.87 and 1.22 in every decile; the riskiest decile has 60 times the claim frequency of the safest. In the double-lift
chart the champion tracks observed frequency (0.07 to 3.01 of the mean, observed 0.08 to 2.67) while the traditional
tariff is flat (0.92 to 1.10).

![**Figure 4.** Observed and champion-predicted claim frequency by harsh-braking band.](../reports/figures/07_harsh_braking_dose_response.png)


![**Figure 5.** Observed over expected claims by decile of the champion's prediction.](../reports/figures/08_calibration_deciles.png)


### 4.3 Severity and pure premium

Gamma deviance falls from 1.398 (null) to 1.349 for the champion severity GLM (traditional GLM 1.308; LightGBM 1.295,
which uses more variables). Pure-premium Gini rises from 0.432 (traditional) to 0.564 (champion, +0.132, CI 0.094-0.175)
and 0.588 (challenger).

### 4.4 Implementation checks

One-way A/E is 1.00 on every categorical factor, but ranges from 0.86 to 1.22 across harsh-braking bands and from 0.79
to 1.11 across mileage bands: the log-linear form is too rigid at the tails. Moving from the traditional tariff
changes 93 % of premiums by more than 10 % (55 % down, 38 % up). Under a ±25 % cap, 83 % of customers reach the cap
and the off-balance factor rises from 1.025 to 1.614.

![**Figure 6.** One-way actual over expected claims of the champion by rating factor (out-of-fold).](../reports/figures/11_one_way_actual_vs_expected.png)


![**Figure 7.** Distribution of premium changes from the traditional to the champion tariff, uncapped and with a ±25 % cap.](../reports/figures/12_dislocation.png)


### 4.5 Indonesian business case

| Risk quintile | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| Claims ratio, flat tariff | 4 % | 12 % | 20 % | 34 % | 114 % |
| Claims ratio, risk-based inside the band | 4 % | 13 % | 20 % | 33 % | 110 % |

Table: **Table 5.** Claims ratio by quintile of predicted pure premium; losses scaled to a 40 % portfolio claims ratio under a flat mid-band tariff.

The riskiest quintile carries 65 % of claims and 23 % of premium. If 10 / 25 / 50 % of the customers who would pay
less switch to a telematics competitor, the incumbent's claims ratio rises from 39.9 % to 41.4 / 44.0 / 48.4 %, while
the competitor's book runs at 9-12 %. Coaching that cuts harsh events by 10 / 20 / 30 % in the riskiest fifth reduces
expected claims by 2.8 / 5.7 / 8.7 %, about Rp 11 / 23 / 35 billion per Rp 1 trillion of premium.

![**Figure 8.** Premium and claims by risk quintile under a flat mid-band tariff.](../reports/figures/13_cross_subsidy_quintiles.png)


### 4.6 Raw sensor data

| Driver | Trips | km | Harsh brakes per 1,000 km (95 % CI) |
|---|---:|---:|---|
| alonso | 3 | 311.5 | 25.7 (11.1-50.6) |
| andres | 1 | 55.7 | 35.9 (4.3-129.7) |
| yolanda | 1 | 108.9 | 27.5 |
| pablo | 1 | 51.5 | 0 |

Table: **Table 6.** Rating variables built from raw 1 Hz data, with exact Poisson 95 % intervals.

Three of four drivers sit at the 98th-99th percentile of the portfolio. At a typical rate of 4 harsh brakes per
1,000 km, about 15,000 km are needed for ±25 % credibility.

![**Figure 9.** Harsh-brake rates of the Quito drivers against the portfolio distribution, same event definition.](../reports/figures/03_sensor_vs_portfolio.png)

### 4.7 External benchmark on real claims

| Model | Poisson deviance | Deviance explained | Gini, grouped | Gini, random |
|---|---:|---:|---:|---:|
| Homogeneous | 0.6249 | 0 % | 0 | 0 |
| Poisson GLM | 0.5936 | 5.0 % | 0.293 | 0.293 |
| LightGBM | 0.5731 | 8.3 % | 0.350 | 0.354 |

Table: **Table 7.** Out-of-fold results on real claims, five folds grouped by rating profile (deviance) and the Gini under both split designs.

The GLM is calibrated in every decile (observed over expected 0.92-1.04) and the riskiest decile has 6.6 times the
frequency of the safest. LightGBM leads by 0.057 Gini (95 % CI 0.053-0.062; 200 group-bootstrap resamples), and the
lead is almost identical under a random split (0.061). On the synthetic portfolio the same comparison gave 0.125 and
0.031. The double lift shows that where the two models disagree most, LightGBM is closer to the observed frequency;
the GLM under-prices the profiles that interactions would separate.

![**Figure 10.** Left: the challenger's Gini lead under random and grouped splits, synthetic portfolio against real claims. Right: decile calibration on real claims.](../reports/figures/16_benchmark_real_claims.png)

### 4.8 Score decomposition and discrimination-free pricing

Following Fissler, Lorentzen & Mayer (2023), the out-of-fold Poisson deviance $S$ of each model is decomposed as
$S = \mathrm{MCB} - \mathrm{DSC} + \mathrm{UNC}$, where the recalibrated forecast is an exposure-weighted isotonic
regression of observed frequency on the prediction. Telematics raises discrimination from 0.0119 (traditional GLM) to
0.0512 (champion) and 0.0571 (challenger), while miscalibration stays between 0.0013 and 0.0017. On freMTPL2 the GLM
and LightGBM reach a discrimination of 0.0321 and 0.0523 with miscalibration below 0.001. The gains are therefore gains
in ranking, not in calibration.

Following Lindholm, Richman, Tsanakas & Wüthrich (2022), the discrimination-free price with respect to gender $D$ is
$h^*(x) = \sum_d \mu(x, d)\, P(D = d)$, rebalanced to the portfolio claims. With telematics in the model gender is not
significant ($p = 0.25$), and the champion (gender removed) differs from $h^*$ by at most 2.4 % and by less than 0.7 %
for 95 % of policies: the remaining factors carry almost no gender proxy.

![**Figure 11.** Left: discrimination and miscalibration components of the Poisson deviance. Right: champion premium relative to the discrimination-free premium.](../reports/figures/18_literature_methods.png)

### 4.9 Regional benchmarks

| Portfolio | Factor | Relativity (95 % CI) |
|---|---|---|
| Swedish motorcycles | Big-city centre vs small towns | 4.34 (3.53-5.34) |
| | Owner 16-25 vs 41-50 | 5.77 (4.57-7.29) |
| | Vehicle age 0-1 vs 6-10 years | 2.38 (1.87-3.03) |
| | Bonus class (LR test) | p = 0.20 |
| Singapore | NCD 50 % vs 0 % | 0.50 (0.38-0.67) |
| | Driver age (LR test) | p = 0.88 |

Table: **Table 8.** Poisson GLM relativities on the regional portfolios.

On motorcycles the GLM reaches an out-of-fold Gini of 0.57 (95 % CI 0.53-0.60; five folds repeated three times);
dropping bonus class and gender leaves it unchanged, and LightGBM on the same factors adds 0.004 (CI −0.007 to 0.012).
The Singapore GLM reaches 0.23 (CI 0.19-0.29). Location and vehicle age drive motorcycle partial-casco claims, while
the bonus class, which reflects past driving, does not; in Singapore the NCD carries the information of driver age.

![**Figure 12.** Observed and fitted claim frequency: Swedish motorcycles by area, owner age and vehicle age; Singapore by No Claims Discount.](../reports/figures/19_regional_benchmarks.png)


## 5. Discussion

**From traditional rating to data-driven pricing.** The study does not replace the actuarial tariff; the filed model
remains a GLM. What changes is the data (measured behaviour instead of declared proxies), the validation (grouped
cross-validation, bootstrap intervals, score decomposition and an external benchmark instead of in-sample
actual-versus-expected), the treatment of fairness (testing for proxy discrimination rather than only omitting
protected factors), the insurer's role (reducing risk through feedback, not only pricing it) and the delivery (a
tested pipeline and a tariff exported for a rating engine). Table 9 summarises the contrast.

| | Traditional rating | Data-driven pricing |
|---|---|---|
| Data | Declared at quotation | Measured driving: distance, time of day, harsh events |
| Rating factors | Proxies for risk | Direct measures of use and behaviour |
| Model | GLM and judgement | GLM champion with a machine-learning challenger |
| Validation | In-sample fit and A/E | Grouped CV, bootstrap CIs, score decomposition, external benchmark |
| Fairness | Omit protected factors | Also test for proxy discrimination |
| Insurer's role | Price risk, pay claims | Also reduce risk through feedback |
| Delivery | Spreadsheets, yearly review | Tested pipeline, tariff as data, reproducible rerun |

Table: **Table 9.** Traditional motor rating and the data-driven pricing studied here.

**Telematics is a data advantage, not an algorithm advantage.** The gain from telematics data (+0.29 Gini) is about
13 times the gain from replacing the GLM with gradient boosting (+0.022). A filed tariff should therefore remain a GLM,
with the challenger used to locate structure the GLM misses. The one-way A/E points to the same place: banding or
splines for mileage and harsh braking are the next version.

**Fairness and data availability cost little.** Gender adds nothing once driving is measured, consistent with
Verbelen et al. (2018), and credit score, which Indonesian motor insurers generally cannot use, costs 0.011 Gini.

**Under OJK bands, value comes from outside the price.** Pricing within a ±3.8 % band barely changes the cross-subsidy
(claims ratio of the riskiest quintile 114 % → 110 %). The larger effects come from keeping good risks (adverse
selection), reducing claims through coaching, and underwriting actions such as renewal review of the riskiest decile.

**The evaluation design was necessary, and the method holds on real claims.** On freMTPL2 the split design hardly
changes the challenger's lead, while on the synthetic portfolio it quadruples it. The gap is therefore a property of
SMOTE generation, which justifies the cluster-grouped design. The same pipeline is calibrated on real claims, and the
challenger again points to missing structure in a GLM without interactions.

**Motorcycles need location as much as behaviour.** On real motorcycle claims, location and vehicle age dominate and
the bonus class is not significant, because partial casco covers perils that do not depend on driving. For Indonesian
motorcycle cover, where theft is a main peril, telematics should add location and parking data, and harsh events
mainly for damage cover. With about 700 claims a small GLM is sufficient, the same scale as a 5,000-policy pilot.

**Relativities do not transfer between markets.** Event rates depend on traffic and device. A local pilot must
calibrate thresholds and refit relativities on local claims before pricing.

## 6. Limitations

- The claims data is synthetic and Canadian; relative effects transfer more safely than levels. The real-claims
  benchmark has no telematics, so it validates the method, not the telematics effects.
- Telematics and claims are observed in the same period; a production tariff must use prior-period driving.
- The raw-data analysis covers four drivers and demonstrates the method only.
- The OJK band is one example; real bands depend on vehicle category and region.
- The coaching and switching effects are scenarios, not causal estimates.
- Likelihood-ratio p-values are optimistic under the SMOTE structure.

## 7. Recommendation

A 6-12 month smartphone telematics pilot with 2,000-5,000 consenting policies in one *wilayah* (UU No. 27/2022 on
personal data protection), event thresholds calibrated on local traffic, randomised coaching with a control group,
and a refit of the champion GLM with banded telematics factors on local claims. The phases, durations, team and
pilot credibility are set out in the [adoption roadmap](adoption_roadmap.md): first value from the insurer's own data
after about four months, a filed telematics tariff after 17-23 months.

## References

- Boucher, J.-P., Côté, S., & Guillen, M. (2017). Exposure as duration and distance in telematics motor insurance using generalized additive models. *Risks*, 5(4), 54.
- Dutang, C., & Charpentier, A. (2024). *CASdatasets: Insurance datasets* (R package), data set freMTPL2freq.
- Fissler, T., Lorentzen, C., & Mayer, M. (2023). Model comparison and calibration assessment: user guide for consistent scoring functions in machine learning and actuarial practice. arXiv:2202.12780.
- Frees, E. W., & Valdez, E. A. (2008). Hierarchical insurance claims modeling. *Journal of the American Statistical Association*, 103, 1457-1469.
- Gao, G., Wang, H., & Wüthrich, M. V. (2021). Boosting Poisson regression models with telematics car driving data. *Machine Learning*.
- Gunawan, Faizal, & Susyanto (2024). Adapting the insurance pricing model for distribution channel expansion using the Bayesian GLM. *Operations Research and Decisions*, 34(4).
- Goldburd, M., Khare, A., Tevet, D., & Guller, D. (2020). *Generalized Linear Models for Insurance Rating* (CAS Monograph 5, 2nd ed.). Casualty Actuarial Society.
- Guillen, M., Nielsen, J. P., & Pérez-Marín, A. M. (2021). Near-miss telematics in motor insurance. *Journal of Risk and Insurance*, 88(3), 569-589.
- Lindholm, M., Richman, R., Tsanakas, A., & Wüthrich, M. V. (2022). Discrimination-free insurance pricing. *ASTIN Bulletin*, 52(1), 55-89.
- Marcillo, P. et al. (2024). POLIDriving: A public-access driving dataset for road traffic safety analysis. *Applied Sciences*, 14(14), 6300.
- Noll, A., Salzmann, R., & Wüthrich, M. V. (2018). Case study: French motor third-party liability claims. SSRN 3164764.
- Ohlsson, E., & Johansson, B. (2010). *Non-Life Insurance Pricing with Generalized Linear Models*. Springer.
- Otoritas Jasa Keuangan (2017). SEOJK 6/SEOJK.05/2017 on premium rates for property and motor vehicle insurance.
- So, B., Boucher, J.-P., & Valdez, E. A. (2021). Synthetic dataset generation of driver telematics. *Risks*, 9(4), 58.
- Verbelen, R., Antonio, K., & Claeskens, G. (2018). Unravelling the predictive power of telematics data in car insurance pricing. *JRSS Series C*, 67(5), 1275-1304.
- Wüthrich, M. V., & Merz, M. (2023). *Statistical Foundations of Actuarial Learning and its Applications*. Springer.

---

*Code and reproducible results:* [README](../README.md) · [Model card](../reports/model_card.md) ·
[Metrics](../reports/metrics/pricing_metrics.json) · [Rating factor table](../reports/rating_factor_table.csv)
