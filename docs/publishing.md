# Publishing to the Hugging Face Hub

`vietquant publish` pushes a folder to the Hugging Face Hub with the standard library only (`urllib`), so a dataset built by [`vietquant training build`](training-data.md) or a model folder with a model card can go public without installing `huggingface_hub`.

```bash
vietquant publish hf-dataset quant-data --repo your-name/vietquant-demo            # dry run
HF_TOKEN=hf_... vietquant publish hf-dataset quant-data --repo your-name/vietquant-demo --yes
vietquant publish hf-model ./my-model --repo your-name/my-model --private --yes
```

| Option | Meaning |
|---|---|
| `--repo user/name` | Target repository (user or organisation, then name) |
| `--private` | Create the repository as private (default public) |
| `--token-env NAME` | Environment variable holding the token (default `HF_TOKEN`) |
| `--revision` | Branch to commit to (default `main`) |
| `--endpoint` | Hub URL (default `https://huggingface.co`); `http://` only for `localhost` |
| `--message` | Commit message |
| `--dry-run` | Print the plan only. This is the default |
| `--yes` | Send the requests. Excludes `--dry-run` |
| `--json` | Print the plan (or the result) as JSON |

## Safety rules

- **Dry run by default.** Without `--yes` nothing is sent and no token is needed. The plan lists the files with sizes and SHA-256 hashes, the repository, the visibility, and every request in order.
- **The token comes from an environment variable only**, never from an argument, a file or a prompt. It is never printed or written; if the Hub echoes it in an error body it is replaced by `***`. It is sent only to the endpoint's own origin over HTTPS. Redirects are refused, so an `Authorization` header cannot follow a redirect to another host. LFS upload addresses on other hosts get no token.
- **A dataset is verified first.** `hf-dataset` runs `vietquant.training.build.verify_build` on the folder: every file listed in `manifest.json` must exist and match its SHA-256, or the command stops and names the files.
- **A model needs a model card.** `hf-model` requires a `README.md` and at least one more file. Both commands lint the `README.md` with the compliance phrase list (advice or promise wording is refused).
- **Licensed data stays home.** Every [data pack](data-packs.md) `pack.json` in the folder is read before a plan exists. A file it describes (paths relative to the `pack.json`) is planned only when `vietquant data pack export` would copy it, that is `allowed` with a licence text, and when its bytes still match the pack's SHA-256; otherwise both commands stop and name the file and the reason. Lake partitions (`kind=...` directories) that no pack in the folder describes are refused, because their licence is unknown. Files no pack describes are not judged: what you put in the folder is your responsibility.
- Hidden files and `__pycache__` are skipped; symbolic links are refused.

A real dry run on a built dataset (the middle of the file list is cut):

```console
$ vietquant training recipe --out recipe.json && vietquant training build recipe.json --out quant-data
wrote recipe.json
Built vietquant-quant-starter in quant-data
  sft         train 314, validation 44, test 42
  rlvr        train 156, validation 20, test 24
  preference  train 176, validation 40, test 24
  agentic     train 9, validation 2, test 1
  pretrain    train 383
  files 22, card README.md, manifest.json
$ vietquant publish hf-dataset quant-data --repo your-name/vietquant-demo
plan: publish dataset your-name/vietquant-demo (public, revision main)
endpoint: https://huggingface.co
token: $HF_TOKEN is not set (value never shown)
files (26, 2248227 bytes):
  README.md                                       13161 B  sha256 d5510c72688f91ee…  regular
  agentic/test.openai.jsonl                        3813 B  sha256 a31261d4db280352…  regular
  …
  stats.json                                       9058 B  sha256 5ff54ce64200829b…  regular
requests:
  POST https://huggingface.co/api/repos/create
  POST https://huggingface.co/api/datasets/your-name/vietquant-demo/preupload/main
  POST https://huggingface.co/api/datasets/your-name/vietquant-demo/commit/main
note: manifest.json verified: every listed file matches its SHA-256
note: files above 10485760 bytes go through LFS; the Hub decides for the rest
dry run: nothing was sent; add --yes to publish
```

## Request sequence

What `--yes` sends, in order. Endpoint shapes were read from the `huggingface_hub` sources (see [Sources](#sources)); the Hub's OpenAPI description is the reference for fields.

1. **Create the repository.** `POST /api/repos/create` with `{"name", "organization", "type": "dataset" | "model", "visibility": "public" | "private"}`. HTTP `409` means it exists and is reused; any other error stops the run.
2. **Ask how to upload each file.** `POST /api/{datasets|models}/{repo_id}/preupload/{revision}` with `{"files": [{"path", "sample", "size"}]}` where `sample` is the first 512 bytes in base64, in batches of 256 files. The Hub answers per file `uploadMode`: `regular` (small, goes inline in the commit) or `lfs` (large or matching the repository's LFS rules), and `shouldIgnore` (the repo's `.gitignore` excludes it; the file is skipped). Empty files are always sent as `regular`.
3. **Upload the LFS files.** `POST /{datasets/}{repo_id}.git/info/lfs/objects/batch` (Git LFS batch API) with `{"operation": "upload", "transfers": ["basic", "multipart"], "objects": [{"oid", "size"}], "hash_algo": "sha256", "ref": {"name": revision}}`. For each object that comes back with actions: with a `chunk_size` header, `PUT` each part to its address and finish with a `POST` of `{"oid", "parts": [{"partNumber", "etag"}]}` to the completion address; otherwise one `PUT` of the whole file; then the `verify` `POST` `{"oid", "size"}` if the Hub gave one. An object without actions is already stored.
4. **Commit.** `POST /api/{datasets|models}/{repo_id}/commit/{revision}` with `Content-Type: application/x-ndjson`, one JSON object per line: `{"key": "header", "value": {"summary", "description"}}`, then `{"key": "file", "value": {"content": <base64>, "path", "encoding": "base64"}}` for regular files and `{"key": "lfsFile", "value": {"path", "algo": "sha256", "oid", "size"}}` for LFS files. The answer carries `commitUrl` and `commitOid`.

The plan lists the files with an *expected* upload mode (`lfs` above 10 MiB, else `regular`); the real mode is whatever step 2 answers.

## Tests and limits

The request sequence is tested against a local fake Hub (`tests/test_publish_hf.py`) that records every request: repository creation and reuse, preupload bodies, single-part and multipart LFS uploads, the NDJSON commit, ignored files, the token header, scrubbing, refused redirects and the dry run. **It has not been run against the live Hub**: no account was used, and the Hub can add fields or change limits. The Hub's newer Xet storage is not used; the legacy LFS path stays supported, and this command asks only for the `basic` and `multipart` transfers. If a response is not in the shape above, the command stops with the step name.

Publishing makes the folder public (unless `--private`). Check licences of anything you ingested, and keep personal and licensed data out; the training builder's own datasets are synthetic.

## Sources

- Hugging Face, [Hub API endpoints](https://huggingface.co/docs/hub/en/api) and the [OpenAPI description](https://huggingface.co/.well-known/openapi.json).
- `huggingface_hub`, [`_commit_api.py`](https://github.com/huggingface/huggingface_hub/blob/main/src/huggingface_hub/_commit_api.py): the preupload request (`/api/{repo_type}s/{repo_id}/preupload/{revision}`, `sample`, `uploadMode`, `shouldIgnore`) and the NDJSON commit payload (`header`, `file`, `lfsFile`; `POST /api/{repo_type}s/{repo_id}/commit/{revision}`).
- `huggingface_hub`, [`lfs.py`](https://github.com/huggingface/huggingface_hub/blob/main/src/huggingface_hub/lfs.py): the LFS batch request (`/{datasets/}{repo_id}.git/info/lfs/objects/batch`), single-part and multipart upload, completion payload and verify call; [Git LFS batch API](https://github.com/git-lfs/git-lfs/blob/main/docs/api/batch.md).
- `huggingface_hub`, [`hf_api.py`](https://github.com/huggingface/huggingface_hub/blob/main/src/huggingface_hub/hf_api.py) `create_repo`: `POST /api/repos/create` with `name`, `organization`, `type`, `visibility`, and the handling of `409`.
