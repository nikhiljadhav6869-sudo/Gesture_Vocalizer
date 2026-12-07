# ASL handshape validation and follow-up clips

Georgia Institute of Technology and the Deaf Professional Arts Network publish PopSign ASL v1.0 under CC BY 4.0. This sample uses original recordings from the game archives. Local processing extracts normalized hand/body/face landmarks. Source URLs, byte ranges and SHA-256 checksums are pinned in `sources.csv`. [Dataset and author credits](https://signdata.cc.gatech.edu/view/datasets/popsign_v1_0/index.html) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

| Publisher split | Words | Selection | Purpose |
| --- | --- | --- | --- |
| Validation | Apple, Tree | First four distinct signer IDs per word | Select the handshape threshold using out-of-vocabulary movements |
| Test | Nose, Duck | First four distinct signer IDs per word | Test previously unseen negative words |
| Test | Book, Drink, Shhh | First three distinct signer IDs per word after skipping every original release clip | Test additional examples of supported signs |

Selection follows archive order and was fixed before scoring the candidate. Each signer contributes at most one clip per word. The follow-up test signers can overlap those in the earlier ASL test split. None are ASL training signers. The older five Apple and five Tree test clips were retained as regression cases. Only the separately sourced validation clips were used for threshold selection.

Run `python -m scripts.audit_rejection asl --handshape-audit --prepare-only` before training this model. Run `python -m scripts.audit_rejection asl --handshape-audit --prepare` after both languages' normal data preparation to reproduce the audit against an installed model.
