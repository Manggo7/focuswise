# Data sources and attribution

## Main model dataset

- Contributor: Alveera Shaikh
- Title: Mobile Usage and Productivity Impact Dataset
- Version/date: Version 1, published 24 August 2026
- DOI: https://doi.org/10.17632/thjkkj45fg.1
- License: CC BY 4.0 (as stated on Mendeley Data)
- Local file: `data/raw_distraction_10k.csv`
- Use in FocusWise: screen time, check frequency, perceived distraction, and notification management are the four model inputs. Productivity is kept separate for external association checks. Age group and main purpose are retained as descriptive columns only. The application adds eight contextual questions for study-time reflection and tailored tips; those eight are not model inputs because no equivalent columns exist in this dataset.

Suggested attribution: “Dataset source: Shaikh, A. (2026). Mobile Usage and Productivity Impact Dataset. Mendeley Data, Version 1. https://doi.org/10.17632/thjkkj45fg.1 (CC BY 4.0).”

## Supporting PMPU dataset

- Authors: Yaojie Gao, Xiaorui Liu, Zhao Zhou, Miao Chao, and Tour Liu
- Article: Data for developing computerized adaptive testing of problematic mobile phone use
- Journal: Data in Brief 55 (2024), 110746
- Article DOI: https://doi.org/10.1016/j.dib.2024.110746
- Zenodo record: https://zenodo.org/records/10625336
- License: open-access article states CC BY; check the repository record for the exact dataset license/attribution before redistribution.
- Local file: `data/raw_zenodo_pmpu.csv`
- Use in FocusWise: retained for descriptive reference and research context only; not used to train the digital-distraction model.

The paper describes 1,619 participants in China: 738 middle-school students, 654 undergraduate students, and 227 graduate students. It reports that the seven administered instruments were Chinese versions. The SAPS total score in the CSV is calculated as the sum of SAPS_1 through SAPS_10; it is not used as the digital-distraction index.
