# Push Instructions — DeepFusion3D GitHub + Zenodo

What only you can do (OAuth/sign-in). Follow in this order.

## 0. Prerequisites

- GitHub account (you have `jagriti12`)
- Zenodo account (create at https://zenodo.org/signup if you don't have one — sign in with GitHub for ORCID linking)
- Git installed locally
- The folder `D:\PHD-MANUSCRIPTS_PPT\DEEPFUSION-SUBMITTED\JCP_SUBMISSION\REVISION\github_repo_DeepFusion3D\` is ready

---

## 1. Transfer the three Project-only files from claude.ai

These three files only exist inside your DeepFusion3D claude.ai Project (not on your D: drive):
- `Simulation_clean.py` → goes to `github_repo_DeepFusion3D/src/simulation/clean_simulation.py`
- `Training_clean_STREAM_v8_6_3.py` → goes to `github_repo_DeepFusion3D/src/training/train_clean.py`
- `plot_stair_v6_multitransition.py` → goes to `github_repo_DeepFusion3D/src/plotting/plot_stair_multitransition.py`

Open the Project in claude.ai, click each file, download, rename, and drop in the right folder. Or ask me to fetch them in the next session — I can save them from the Project tool into the repo folder.

---

## 2. Create the GitHub repository

1. Go to https://github.com/new
2. Name: `DeepFusion3D`
3. Description: `A noise-aware multimodal deep learning framework for detecting transitions between dynamical states in 3D single-particle tracking.`
4. Public
5. Do NOT initialize with README, LICENSE, or .gitignore (we have those locally)
6. Click **Create repository**

---

## 3. Push the local folder

Open PowerShell or Git Bash in `D:\PHD-MANUSCRIPTS_PPT\DEEPFUSION-SUBMITTED\JCP_SUBMISSION\REVISION\github_repo_DeepFusion3D\`:

```bash
# First rename the dot-file
move gitignore .gitignore

git init
git add .
git commit -m "Initial commit: DeepFusion3D source code for JCP submission"
git branch -M main
git remote add origin https://github.com/jagriti12/DeepFusion3D.git
git push -u origin main
```

If prompted for authentication, use a GitHub personal access token (Settings → Developer settings → Personal access tokens → Generate new token, give it `repo` scope).

---

## 4. Create the Zenodo deposit

1. Go to https://zenodo.org/uploads/new
2. Resource type: **Dataset**
3. Fill in the metadata fields from `ZENODO_MANIFEST.md`:
   - Title: `DeepFusion3D — trained models and datasets`
   - Creators: six authors in paper order
   - Description: (see manifest)
   - License: CC-BY-4.0
   - Related identifiers: add the GitHub repo URL (`isSupplementTo`), bioRxiv DOI (`isSupplementTo`)
4. Upload the files listed in `ZENODO_MANIFEST.md` sections 1-6. For files above 100 MB, use the Zenodo Python client or the web uploader's chunked upload.
5. **Save as draft first** (do not publish until the paper is accepted).
6. Zenodo assigns a DOI (format: `10.5281/zenodo.25644999`). Copy it.

---

## 5. Fill in the DOI in two places

**A.** In the manuscript (`Main_Manuscript_REV1.docx`):
- Open the Data Availability section
- Replace `10.5281/zenodo.25644999` with the real DOI (keep the blue font)

**B.** In the GitHub README (`github_repo_DeepFusion3D/README.md`):
- Open README.md
- Add a line near the top: `**Data deposit:** https://doi.org/10.5281/zenodo.25644999`
- `git add README.md && git commit -m "Add Zenodo DOI" && git push`

---

## 6. (Optional but recommended) Enable Zenodo-GitHub integration for software releases

If you want GitHub releases of the code to get their own DOIs automatically:

1. Go to https://zenodo.org/account/settings/github/
2. Toggle `DeepFusion3D` ON
3. In GitHub, go to the repo → Releases → Create a new release → Tag `v1.0.0` → Publish
4. Zenodo will mint a software DOI for that release automatically

This is separate from the dataset DOI above.

---

## 7. Publish the Zenodo deposit

Once the paper is **accepted** by JCP:

1. Go to your Zenodo draft
2. Add the final DOI of the accepted paper in Related identifiers
3. Click **Publish**

Before acceptance, leaving it as a draft is fine — reviewers can access it via a secret URL you can share with the editor.

---

## 8. Final check

- [ ] GitHub repo pushed, public, has README + LICENSE visible
- [ ] Zenodo deposit saved as draft (or published if paper accepted)
- [ ] DOI copied back into manuscript DAS (blue, replacing XXXXXXX)
- [ ] DOI added to README.md on GitHub
- [ ] CITATION.cff authors confirmed in correct order (open it, check)
- [ ] One small test: clone the repo in a fresh folder, pip install -r requirements.txt, run `jupyter notebook notebooks/example_inference.ipynb` — notebook runs top to bottom without error
