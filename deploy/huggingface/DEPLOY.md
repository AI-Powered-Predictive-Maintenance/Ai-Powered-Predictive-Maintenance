# Deploy the dashboard on Hugging Face Spaces (free CPU, 16 GB RAM)

Streamlit Community Cloud has about 1 GB RAM and cannot hold PyTorch + SHAP, so use a Docker Space.

1. Create a Space: https://huggingface.co/new-space -> SDK **Docker**, blank template, public.
2. Clone it and copy the project into it:

       git clone https://huggingface.co/spaces/<user>/hexamind && cd hexamind
       cp -r <repo>/{src,ui,xai,reports,artifacts,models,data,.streamlit,requirements.txt,requirements-ui.txt} .
       cp <repo>/Dockerfile.ui Dockerfile
       cp <repo>/deploy/huggingface/README.md README.md
       # data/ must contain raw/ and splits/ only (processed data is rebuilt on demand)

3. In the Dockerfile set `ENV PORT=7860` (Spaces expects port 7860).
4. Optional secrets (Space -> Settings -> Variables and secrets): `LLM_API_KEY` for the cloud assistant. Without it the
   assistant answers from the local grounded model.
5. `git add . && git commit -m "deploy" && git push` - the Space builds and starts by itself.

Check: the app opens on the Fleet Overview in **local mode** (banner in the sidebar). To use the real backend set
`HEXAMIND_API_URL` to the API address, for example a second Space or Render service running `Dockerfile`.
