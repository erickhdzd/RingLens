**Attacks on the retrieval layer.**

| Threat | Setting | Result | Detail |
|---|---|---|---|
| Prompt injection via tx_extra | grounded reports 1.00 | payload leaks 0 | largest score change 0.0e+00 |
| Memory poisoning, 0% of memory | unscreened | recall @ 1% FPR 0.193 [0.175, 0.211] | PR-AUC 0.295 [0.274, 0.317] |
| Memory poisoning, 0% of memory | screened | recall @ 1% FPR 0.193 [0.175, 0.211] | PR-AUC 0.295 [0.274, 0.317] |
| Memory poisoning, 1% of memory | unscreened | recall @ 1% FPR 0.191 [0.174, 0.209] | PR-AUC 0.293 [0.271, 0.315] |
| Memory poisoning, 1% of memory | screened | recall @ 1% FPR 0.193 [0.175, 0.211] | PR-AUC 0.295 [0.274, 0.317] |
| Memory poisoning, 5% of memory | unscreened | recall @ 1% FPR 0.188 [0.170, 0.206] | PR-AUC 0.288 [0.266, 0.310] |
| Memory poisoning, 5% of memory | screened | recall @ 1% FPR 0.193 [0.175, 0.211] | PR-AUC 0.295 [0.274, 0.317] |
| Memory poisoning, 20% of memory | unscreened | recall @ 1% FPR 0.181 [0.163, 0.198] | PR-AUC 0.281 [0.259, 0.304] |
| Memory poisoning, 20% of memory | screened | recall @ 1% FPR 0.193 [0.175, 0.211] | PR-AUC 0.295 [0.274, 0.317] |
