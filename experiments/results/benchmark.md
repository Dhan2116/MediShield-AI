| Setup                         |   AUC-ROC |     F1 | Per-hospital Variance   | Epsilon   |
|:------------------------------|----------:|-------:|:------------------------|:----------|
| Siloed (avg across hospitals) |    0.4648 | 0.4241 | -                       | -         |
| Centralised                   |    0.5032 | 0.322  | -                       | -         |
| Federated (FedAvg, 20 rounds) |    0.6344 | 0.2651 | 0.0799                  | -         |
| Federated + DP (ε=8)          |    0.4025 | 0.0541 | 0.0622                  | 59.7937   |
| Federated + q-FedAvg          |    0.5335 | 0.4035 | 0.0287                  | -         |
