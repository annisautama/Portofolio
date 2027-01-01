# Data

Both files are public, real and unchanged apart from the column selection noted below.

| File | What it is | Source and licence |
|---|---|---|
| `raw/credit_card_default.csv` | 30,000 credit card accounts in Taiwan, six monthly statements (April to September 2005) and whether the October payment was missed | UCI Machine Learning Repository, *Default of Credit Card Clients* (Yeh & Lien, 2009), CC BY 4.0 |
| `raw/lending_club_36m_2013_2014.csv.gz` | 262,992 Lending Club 36-month loans issued in 2013 and 2014, with lifetime cash flows: principal, interest and late fees paid, and recoveries from debt sale after charge-off | OpenML dataset 43502 *Online-P2P-Lending* (Lending Club and Prosper loans), CC BY-SA 4.0. Kept: Lending Club, 36-month term, issued 2013–2014, 13 columns |

Every 2013–2014 loan in the extract had finished by the data snapshot (last payment March 2020) except one, which
the analysis drops. The extract is therefore a set of completed loans, so loss, recovery and profit are realised.

Yeh, I-C. and Lien, C-H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability
of default of credit card clients. *Expert Systems with Applications*, 36(2), 2473–2480.

Not affiliated with Lending Club or the UCI repository.
