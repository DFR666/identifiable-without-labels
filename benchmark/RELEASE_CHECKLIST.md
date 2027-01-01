# Release checklist (author action required for DOI)

The benchmark folder is ready to archive; publishing it on Zenodo requires the author's Zenodo account (a personal access token or the web upload form).

1. Create `benchmark_release_v1.0.zip` containing this folder, `scripts/` (E6, E16, E18, E19, E23, E38, E46, E52, E54), `results/` and `scores/README.md` (the score tables are large and already in GitHub; link them instead of duplicating if the archive exceeds 50 GB).
2. In Zenodo, click "New upload", upload the zip, and paste the fields from `zenodo_metadata.json` (title, description, creators, keywords, licence CC-BY-4.0, version 1.0).
3. Add the GitHub repository as a related identifier (`isSupplementTo`).
4. Publish; Zenodo returns a DOI (e.g. 10.5281/zenodo.XXXXXXX). Add the DOI to the manuscript Data availability, to this README and to `CITATION.cff`.
5. Tag the GitHub release `benchmark-v1.0` and put the DOI badge in the repository README.

A DOI cannot be minted from this workspace because no Zenodo credential is available; the package and metadata are complete and can be uploaded unchanged.
