# Lint edits after the checkers (2026-10-22)

`python lint.py paragraphs_v1` against BFI-2 and IPIP-50 (134 descriptors). Three sentences echoed an item and were reworded, keeping high/low mirroring and the part-1 range:

| Where | Echo | Old | New |
| --- | --- | --- | --- |
| E high A p1 | IPIP 21 | You go looking for people, start conversations, take charge, and do everything at full speed. | You go looking for people, do the talking and leading, and keep everything at full speed. |
| E low A p1 | IPIP 21 | You rarely seek company, let others start conversations and lead, and do everything at an easy pace. | You rarely seek company, leave the talking and leading to others, and keep an easy pace. |
| O high B p4 | BFI-2 20 ("music" as one listed descriptor) | ... a show in another language or music you have never heard. | ... a show in another language or songs you have never heard. |

After the edits the lint reports no problems.
