FROM python:3.11-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Pre-bake core media, fonts, git, Node 20 (for yt-dlp JS challenges), and GitHub CLI (gh).
RUN apt-get update -qq \
    && apt-get install -y -qq --no-install-recommends \
        ca-certificates \
        curl \
        git \
        gnupg \
        ffmpeg \
        fontconfig \
        fonts-noto-core \
        fonts-dejavu-core \
    && mkdir -p /etc/apt/keyrings \
    && curl -fsSL https://cli.github.com/packages/githubcli-archive-keyring.gpg \
        | gpg --dearmor -o /etc/apt/keyrings/githubcli-archive-keyring.gpg \
    && chmod go+r /etc/apt/keyrings/githubcli-archive-keyring.gpg \
    && echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/githubcli-archive-keyring.gpg] https://cli.github.com/packages stable main" \
        > /etc/apt/sources.list.d/github-cli.list \
    && curl -fsSL https://deb.nodesource.com/setup_20.x | bash - \
    && apt-get install -y -qq --no-install-recommends gh nodejs \
    && rm -rf /var/lib/apt/lists/*

# Pre-bake Python runtime dependencies (ASR faster-whisper installs only on mode=asr to keep image fast & slim).
RUN python3 -m pip install --no-cache-dir --upgrade \
        edge-tts \
        huggingface_hub \
    && python3 -m pip install --no-cache-dir -U --pre "yt-dlp[default]" yt-dlp-ejs \
        || python3 -m pip install --no-cache-dir -U "yt-dlp[default]"

# System-wide yt-dlp config so Node JS runtime works regardless of container $HOME.
RUN printf '%s\n' '--js-runtimes node' > /etc/yt-dlp.conf \
    && fc-cache -f >/dev/null 2>&1 || true
