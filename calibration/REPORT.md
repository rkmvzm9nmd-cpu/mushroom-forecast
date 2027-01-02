# Model calibration (2027-01-02T08:28Z)

AUC = how often a real find scores above a comparison point (0.5 = no skill, 1 = perfect).
Habitat: finds vs all fungi records in the region (spatial cross-validation).
Timing: find days vs nearby other days at the same place (trained on earlier years, tested on the last two).

## Habitat

| Region | Species | Finds | Rules | Learned (CV) | Used |
|---|---|---|---|---|---|
| massif-central-alps | Liberty cap | 3 | - | - | no |
| massif-central-alps | Field mushroom (rosé des prés) | 13 | 0.75 | - | no |
| massif-central-alps | Cep (cèpe) | 110 | 0.70 | 0.65 | no |
| massif-central-alps | Chanterelle (girolle) | 44 | 0.59 | 0.67 | yes |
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
| scotland-south | Field mushroom (rosé des prés) | 96 | 0.60 | 0.61 | no |
| scotland-south | Cep (cèpe) | 386 | 0.54 | 0.58 | no |
| scotland-south | Chanterelle (girolle) | 341 | 0.50 | 0.56 | no |
| scotland-south | Winter chanterelle | 97 | 0.47 | 0.66 | yes |
| scotland-south | Horn of plenty (trompette) | 23 | 0.70 | - | no |
| scotland-south | Hedgehog (pied de mouton) | 282 | 0.56 | 0.59 | no |
| scotland-highland | Liberty cap | 103 | 0.69 | 0.69 | no |
| scotland-highland | Field mushroom (rosé des prés) | 60 | 0.62 | 0.53 | no |
| scotland-highland | Cep (cèpe) | 997 | 0.53 | 0.53 | no |
| scotland-highland | Chanterelle (girolle) | 1026 | 0.45 | 0.50 | no |
| scotland-highland | Winter chanterelle | 256 | 0.63 | 0.59 | no |
| scotland-highland | Horn of plenty (trompette) | 11 | 0.50 | - | no |
| scotland-highland | Hedgehog (pied de mouton) | 470 | 0.47 | 0.52 | no |

## Timing

| Country | Species | Dated finds | Rules (test) | Learned (test) | Learned params | Used |
|---|---|---|---|---|---|---|
| FR | Liberty cap | 0 | - | - |  | no |
| FR | Field mushroom (rosé des prés) | 8 | 0.46 | - |  | no |
| FR | Cep (cèpe) | 45 | 0.50 | - |  | no |
| FR | Chanterelle (girolle) | 27 | 0.47 | - |  | no |
| FR | Winter chanterelle | 19 | 0.70 | - |  | no |
| FR | Horn of plenty (trompette) | 9 | 0.63 | - |  | no |
| FR | Hedgehog (pied de mouton) | 13 | - | - |  | no |
| RO | Liberty cap | 0 | - | - |  | no |
| RO | Field mushroom (rosé des prés) | 2 | - | - |  | no |
| RO | Cep (cèpe) | 13 | 0.54 | - |  | no |
| RO | Chanterelle (girolle) | 8 | 0.66 | - |  | no |
| RO | Winter chanterelle | 2 | - | - |  | no |
| RO | Horn of plenty (trompette) | 3 | - | - |  | no |
| RO | Hedgehog (pied de mouton) | 0 | - | - |  | no |
| GB-SCT | Liberty cap | 6 | 0.58 | - |  | no |
| GB-SCT | Field mushroom (rosé des prés) | 34 | 0.62 | - |  | no |
| GB-SCT | Cep (cèpe) | 399 | 0.62 | 0.62 | {'lag': [14, 19], 'rain_need': 50, 'temp': [6, 9, 15, 18]} | no |
| GB-SCT | Chanterelle (girolle) | 457 | 0.55 | 0.60 | {'lag': [3, 8], 'rain_need': 35, 'temp': [6, 9, 15, 18]} | yes |
| GB-SCT | Winter chanterelle | 83 | 0.49 | 0.55 | {'lag': [3, 8], 'rain_need': 20, 'temp': [-4, -1, 13, 16]} | no |
| GB-SCT | Horn of plenty (trompette) | 7 | 0.69 | - |  | no |
| GB-SCT | Hedgehog (pied de mouton) | 187 | 0.63 | 0.63 | {'lag': [5, 17], 'rain_need': 20, 'temp': [6, 9, 15, 18]} | no |

## Season (month weights Jan..Dec)

- FR Cep (cèpe) (n=530): [0.07, 0.02, 0.03, 0.08, 0.3, 0.86, 1.0, 0.84, 0.93, 0.87, 0.54, 0.26]
- FR Chanterelle (girolle) (n=245): [0.02, 0.02, 0.02, 0.04, 0.29, 0.96, 1.0, 0.48, 0.22, 0.14, 0.12, 0.09]
- FR Winter chanterelle (n=156): [0.09, 0.17, 0.22, 0.14, 0.02, 0.03, 0.18, 0.43, 0.69, 1.0, 0.83, 0.26]
- FR Horn of plenty (trompette) (n=114): [0.1, 0.02, 0.04, 0.11, 0.04, 0.06, 0.38, 0.58, 0.61, 0.98, 1.0, 0.4]
- FR Hedgehog (pied de mouton) (n=317): [0.12, 0.04, 0.04, 0.04, 0.03, 0.12, 0.45, 0.83, 1.0, 0.94, 0.73, 0.36]
- GB-SCT Liberty cap (n=534): [0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.06, 0.31, 0.8, 1.0, 0.52, 0.09]
- GB-SCT Field mushroom (rosé des prés) (n=303): [0.02, 0.02, 0.02, 0.02, 0.03, 0.11, 0.29, 0.76, 1.0, 0.61, 0.2, 0.03]
- GB-SCT Cep (cèpe) (n=2905): [0.02, 0.02, 0.02, 0.02, 0.02, 0.04, 0.21, 0.72, 1.0, 0.52, 0.1, 0.02]
- GB-SCT Chanterelle (girolle) (n=2992): [0.02, 0.02, 0.02, 0.02, 0.02, 0.17, 0.62, 1.0, 0.88, 0.44, 0.16, 0.06]
- GB-SCT Winter chanterelle (n=664): [0.03, 0.02, 0.02, 0.02, 0.02, 0.02, 0.05, 0.38, 0.91, 1.0, 0.55, 0.17]
- GB-SCT Horn of plenty (trompette) (n=73): [0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.03, 0.37, 1.0, 0.77, 0.18, 0.02]
- GB-SCT Hedgehog (pied de mouton) (n=1301): [0.03, 0.02, 0.02, 0.02, 0.02, 0.02, 0.05, 0.4, 1.0, 0.93, 0.42, 0.14]
