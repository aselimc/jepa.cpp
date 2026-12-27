# shellcheck shell=bash
# Sourced by the download scripts: takes HF_TOKEN from <repo>/.env unless the environment has it.
# The file is parsed, not executed, so nothing else in it can run or leak into the script.
if [ -z "${HF_TOKEN:-}" ] && [ -f "$ROOT/.env" ]; then
  HF_TOKEN="$(sed -n 's/^[[:space:]]*\(export[[:space:]]\{1,\}\)\{0,1\}HF_TOKEN=//p' "$ROOT/.env" | tail -n 1 | tr -d "\"'\r[:space:]")"
fi
if [ -n "${HF_TOKEN:-}" ]; then export HF_TOKEN; else unset HF_TOKEN; fi

# curl with the token, sent to huggingface.co only. The header goes through a file descriptor, so it
# never appears in the process list, and curl drops it when a download redirects to another host.
hfcurl() {
  if [ -n "${HF_TOKEN:-}" ] && [[ "$*" == *"https://huggingface.co/"* ]]; then
    curl -H @<(printf 'Authorization: Bearer %s\n' "$HF_TOKEN") "$@"
  else
    curl "$@"
  fi
}
