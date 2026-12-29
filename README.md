# photo-tagger

Tags pictures with [RAM++](https://github.com/xinyu1205/recognize-anything), on your own machine and without a graphics card. It speaks just enough of OpenAI's Responses API for [tenrankai](https://github.com/theatrus/tenrankai) to use it in place of OpenAI for its AI keywords.

> [!NOTE]
> **For tenrankai, you probably don't need this anymore.** tenrankai now has this tagger built in, with the same model (since 2026-12-28, so not in its release 0.2.1): an `[image_tagger]` section in its `config.toml` is all it takes. If the gallery's server doesn't have the memory, `tenrankai tag-server` runs only the tagger on another machine. [tenrankai's README](https://github.com/theatrus/tenrankai#ai-image-analysis) describes both.
>
> photo-tagger still works, on its own or with other programs, but new work happens in tenrankai. The model here stays available, because tenrankai downloads it from this project's [release](https://github.com/logic/photo-tagger/releases/tag/model-1).

One picture goes in, and a list like this comes out:

> man, red, hat, sunglasses, baseball hat, sky, fair, carnival

- **Private.** Pictures stay on your machine. The service never fetches anything and stores nothing. It doesn't recognize people.
- **Small enough.** About 2 GB of memory at most, and a second or less for each picture on 4 CPU cores. amd64 and arm64.
- **Tags only.** RAM++ knows 4,585 tags, all in English. It writes no descriptions, so the alt text in its answers is always empty.

How good are the tags? In a trial with 466 holiday and everyday photos, it gave about 11 tags for each. Most were right. Some are odd (a "sun hat" that is a cap), so treat them as a help for finding things, not as facts. `IGNORE_TAGS` drops the ones that bother you.

## Start it

You need Docker with Compose, and 1 GB of disk for the model.

```bash
git clone https://github.com/logic/photo-tagger
cd photo-tagger
./get-model.sh
echo "API_KEY=$(openssl rand -hex 32)" >.env
docker compose up --detach
curl --retry 10 --retry-all-errors http://127.0.0.1:8080/healthz
```

The last command prints `ok` once the model is loaded. To build the image yourself, use `docker compose up --detach --build`.

`compose.yaml` only lets the same machine connect. The service speaks plain HTTP, so put a proxy with TLS in front of it if the gallery is on another machine.

## Use it with tenrankai

This needs a tenrankai from 2026-12-27 or later. In its `config.toml`:

```toml
[openai]
api_key = "the API_KEY from .env"
api_url = "http://127.0.0.1:8080/v1/responses"
model = "ram++"
enable_background_analysis = true
background_interval_minutes = 15
background_batch_size = 500
rate_limit_ms = 0
```

If tenrankai runs in a container too, `127.0.0.1` is that container and not your machine. Put both in one Compose network and use `http://photo-tagger:8080/v1/responses`.

tenrankai then works through the whole gallery, and later through new pictures. It keeps these keywords apart from tags you gave yourself. Visitors only see them if their role has `can_see_ai_analysis`.

## Settings

All are environment variables.

| Name | Default | |
|---|---|---|
| `API_KEY` | none, required | A request must carry it, as `Authorization: Bearer KEY` |
| `MODEL_DIR` | `/model` | Where `ram.onnx` and `labels.tsv` are |
| `THREADS` | `2` | CPU threads for one picture. It does one picture at a time |
| `MAX_TAGS` | `15` | The most tags for one picture, most certain first |
| `IGNORE_TAGS` | none | Tags to leave out, with commas between them |
| `LISTEN` | `0.0.0.0:8080` | |

## Use it with something else

`POST /v1/responses` takes a request as OpenAI's API does. It uses the first `input_image` and ignores the prompt and the model's name. The picture has to be in the request, as a base64 `data:` address.

```bash
source .env
{
  printf '{"input":[{"role":"user","content":[{"type":"input_image","image_url":"data:image/jpeg;base64,'
  base64 --wrap=0 photo.jpg
  printf '"}]}]}'
} | curl --header "Authorization: Bearer ${API_KEY}" --header 'Content-Type: application/json' \
      --data-binary @- http://127.0.0.1:8080/v1/responses
```

The answer's text, at `.output[0].content[0].text`, is JSON itself: `{"alt_text":"","keywords":["man","red","hat"]}`.

`GET /healthz` answers once the model is loaded, without a key. The container needs no write access and runs as any user.

## The model

The model is two files, which are in neither the image nor git:

- `ram.onnx` (0.9 GB): RAM++ (Swin-L, 384 pixels), converted to ONNX with 8-bit weights. It gives about 9 of 10 tags that the full model gives, and needs a third less memory.
- `labels.tsv`: the tags, each with the score a picture needs to get it.

`./get-model.sh` downloads them from this project's releases and checks them against `model/SHA256SUMS`. If you'd rather not trust that copy, `model/make.sh OUTDIR` makes the same two files, byte for byte, from the authors' own. It needs an x86-64 machine with 16 GB of memory, podman or docker, and some patience.

## Development

```bash
cargo fmt
cargo clippy --all-targets
cargo test
```

The tests need no model. To run the program outside its image, set `ORT_DYLIB_PATH` to the `libonnxruntime.so` of [ONNX Runtime](https://github.com/microsoft/onnxruntime/releases) 1.20 or later, and `MODEL_DIR` to the model.

A tag like `v0.1.0` publishes the image to `ghcr.io/logic/photo-tagger`. The "Model" workflow, started by hand, makes the model and publishes it as the release `model-1`.

## Licenses

This project is under the [MIT license](LICENSE). The model is by the authors of [Recognize Anything](https://github.com/xinyu1205/recognize-anything) and under the Apache License 2.0; the copy in this project's releases is modified as described above. The image contains ONNX Runtime (MIT).
