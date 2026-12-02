# Model calibration (2026-12-02T03:56Z)

AUC = how often a real find scores above a comparison point (0.5 = no skill, 1 = perfect).
Habitat: finds vs all fungi records in the region (spatial cross-validation).
Timing: find days vs nearby other days at the same place (trained on earlier years, tested on the last two).

## Habitat

| Region | Species | Finds | Rules | Learned (CV) | Used |
|---|---|---|---|---|---|
| massif-central-alps | Liberty cap | 3 | - | - | no |
| massif-central-alps | Field mushroom (rosé des prés) | 14 | 0.75 | - | no |
| massif-central-alps | Cep (cèpe) | 110 | 0.70 | 0.73 | yes |
| massif-central-alps | Chanterelle (girolle) | 43 | 0.59 | 0.71 | yes |
| massif-central-alps | Winter chanterelle | 31 | 0.78 | - | no |
| massif-central-alps | Horn of plenty (trompette) | 15 | 0.48 | - | no |
| massif-central-alps | Hedgehog (pied de mouton) | 39 | 0.57 | - | no |
| brasov-fagaras | Liberty cap | 0 | - | - | no |
| brasov-fagaras | Field mushroom (rosé des prés) | 2 | - | - | no |
| brasov-fagaras | Cep (cèpe) | 22 | 0.46 | - | no |
| brasov-fagaras | Chanterelle (girolle) | 10 | 0.36 | - | no |
| brasov-fagaras | Winter chanterelle | 2 | - | - | no |
| brasov-fagaras | Horn of plenty (trompette) | 4 | - | - | no |
| brasov-fagaras | Hedgehog (pied de mouton) | 0 | - | - | no |
| scotland-south | Liberty cap | 8 | 0.49 | - | no |
| scotland-south | Field mushroom (rosé des prés) | 96 | 0.60 | 0.60 | no |
| scotland-south | Cep (cèpe) | 386 | 0.54 | 0.57 | no |
| scotland-south | Chanterelle (girolle) | 341 | 0.50 | 0.56 | no |
| scotland-south | Winter chanterelle | 97 | 0.47 | 0.65 | yes |
| scotland-south | Horn of plenty (trompette) | 23 | 0.70 | - | no |
| scotland-south | Hedgehog (pied de mouton) | 280 | 0.56 | 0.57 | no |
| scotland-highland | Liberty cap | 103 | 0.69 | 0.72 | yes |
| scotland-highland | Field mushroom (rosé des prés) | 60 | 0.62 | 0.53 | no |
| scotland-highland | Cep (cèpe) | 995 | 0.53 | 0.54 | no |
| scotland-highland | Chanterelle (girolle) | 1026 | 0.45 | 0.50 | no |
| scotland-highland | Winter chanterelle | 256 | 0.63 | 0.59 | no |
| scotland-highland | Horn of plenty (trompette) | 11 | 0.50 | - | no |
| scotland-highland | Hedgehog (pied de mouton) | 470 | 0.47 | 0.53 | no |

## Timing

| Country | Species | Dated finds | Rules (test) | Learned (test) | Learned params | Used |
|---|---|---|---|---|---|---|
| FR | Liberty cap | 0 | - | - |  | no |
| FR | Field mushroom (rosé des prés) | 0 | - | - |  | no |
| FR | Cep (cèpe) | 0 | - | - |  | no |
| FR | Chanterelle (girolle) | 0 | - | - |  | no |
| FR | Winter chanterelle | 0 | - | - |  | no |
| FR | Horn of plenty (trompette) | 0 | - | - |  | no |
| FR | Hedgehog (pied de mouton) | 0 | - | - |  | no |
| RO | Liberty cap | 0 | - | - |  | no |
| RO | Field mushroom (rosé des prés) | 0 | - | - |  | no |
| RO | Cep (cèpe) | 0 | - | - |  | no |
| RO | Chanterelle (girolle) | 0 | - | - |  | no |
| RO | Winter chanterelle | 0 | - | - |  | no |
| RO | Horn of plenty (trompette) | 0 | - | - |  | no |
| RO | Hedgehog (pied de mouton) | 0 | - | - |  | no |
| GB-SCT | Liberty cap | 0 | - | - |  | no |
| GB-SCT | Field mushroom (rosé des prés) | 0 | - | - |  | no |
| GB-SCT | Cep (cèpe) | 0 | - | - |  | no |
| GB-SCT | Chanterelle (girolle) | 0 | - | - |  | no |
| GB-SCT | Winter chanterelle | 0 | - | - |  | no |
| GB-SCT | Horn of plenty (trompette) | 0 | - | - |  | no |
| GB-SCT | Hedgehog (pied de mouton) | 0 | - | - |  | no |

## Season (month weights Jan..Dec)

- FR Cep (cèpe) (n=533): [0.07, 0.02, 0.02, 0.08, 0.3, 0.87, 1.0, 0.82, 0.91, 0.86, 0.53, 0.25]
- FR Chanterelle (girolle) (n=245): [0.02, 0.02, 0.02, 0.03, 0.3, 0.98, 1.0, 0.47, 0.22, 0.13, 0.11, 0.09]
- FR Winter chanterelle (n=157): [0.07, 0.16, 0.21, 0.13, 0.02, 0.03, 0.18, 0.41, 0.68, 1.0, 0.78, 0.21]
- FR Horn of plenty (trompette) (n=117): [0.1, 0.02, 0.04, 0.11, 0.04, 0.06, 0.38, 0.59, 0.64, 1.0, 0.99, 0.4]
- FR Hedgehog (pied de mouton) (n=318): [0.12, 0.04, 0.03, 0.04, 0.03, 0.13, 0.46, 0.84, 1.0, 0.94, 0.73, 0.36]
- GB-SCT Liberty cap (n=531): [0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.06, 0.31, 0.79, 1.0, 0.52, 0.09]
- GB-SCT Field mushroom (rosé des prés) (n=303): [0.02, 0.02, 0.02, 0.02, 0.03, 0.11, 0.29, 0.76, 1.0, 0.61, 0.2, 0.03]
- GB-SCT Cep (cèpe) (n=2903): [0.02, 0.02, 0.02, 0.02, 0.02, 0.04, 0.21, 0.72, 1.0, 0.52, 0.1, 0.02]
- GB-SCT Chanterelle (girolle) (n=2988): [0.02, 0.02, 0.02, 0.02, 0.02, 0.17, 0.62, 1.0, 0.88, 0.44, 0.16, 0.06]
- GB-SCT Winter chanterelle (n=663): [0.03, 0.02, 0.02, 0.02, 0.02, 0.02, 0.05, 0.38, 0.91, 1.0, 0.55, 0.17]
- GB-SCT Horn of plenty (trompette) (n=73): [0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.03, 0.37, 1.0, 0.77, 0.18, 0.02]
- GB-SCT Hedgehog (pied de mouton) (n=1299): [0.03, 0.02, 0.02, 0.02, 0.02, 0.02, 0.05, 0.4, 1.0, 0.93, 0.42, 0.14]
