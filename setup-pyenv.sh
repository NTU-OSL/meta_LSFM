#!/usr/bin/env bash
set -euo pipefail

###------------------------------------------------------------
### Config
###------------------------------------------------------------
LOCALE="en_US.UTF-8"
PYENV_ROOT="${PYENV_ROOT:-$HOME/.pyenv}"

###------------------------------------------------------------
### Helper: sudo or not
###------------------------------------------------------------
if [ "$(id -u)" -eq 0 ]; then
  SUDO=""
elif command -v sudo >/dev/null 2>&1; then
  SUDO="sudo"
else
  echo "此腳本需要 root 權限或 sudo，請用 root 執行或安裝 sudo。" >&2
  exit 1
fi

###------------------------------------------------------------
### Check package manager
###------------------------------------------------------------
if ! command -v apt-get >/dev/null 2>&1; then
  echo "目前只支援 Debian/Ubuntu (apt-get)，偵測不到 apt-get。" >&2
  exit 1
fi

echo ">>> [1/5] 更新套件列表..."
$SUDO apt-get update -y

echo ">>> [2/5] 安裝 locales、curl、git 和 pyenv 相關依賴套件..."
$SUDO apt-get install -y --no-install-recommends \
  locales ca-certificates \
  curl git \
  make build-essential \
  libssl-dev zlib1g-dev libbz2-dev libreadline-dev libsqlite3-dev \
  libncursesw5-dev xz-utils tk-dev \
  libxml2-dev libxmlsec1-dev libffi-dev liblzma-dev

###------------------------------------------------------------
### Setup locale: en_US.UTF-8
###------------------------------------------------------------
echo ">>> [3/5] 設定 locale 為 ${LOCALE} ..."
# 在 Ubuntu 上，可以直接指定要產生的 locale
$SUDO locale-gen "${LOCALE}"
$SUDO update-locale "LANG=${LOCALE}"

echo "目前 locale 設定："
locale || true

###------------------------------------------------------------
### Install pyenv via official installer
###------------------------------------------------------------
if [ -d "${PYENV_ROOT}" ]; then
  echo ">>> [4/5] 偵測到已有 ${PYENV_ROOT}，略過 pyenv 安裝步驟。"
else
  echo ">>> [4/5] 下載並安裝 pyenv 到 ${PYENV_ROOT} ..."
  # 官方推薦：curl -fsSL https://pyenv.run | bash
  curl -fsSL https://pyenv.run | bash
fi

###------------------------------------------------------------
### Configure shell (Bash): ~/.bashrc & ~/.profile
### 依 pyenv 官方 README 建議：
###   export PYENV_ROOT="$HOME/.pyenv"
###   [[ -d $PYENV_ROOT/bin ]] && export PATH="$PYENV_ROOT/bin:$PATH"
###   eval "$(pyenv init - bash)"
###------------------------------------------------------------
PYENV_SNIPPET='export PYENV_ROOT="$HOME/.pyenv"
[[ -d $PYENV_ROOT/bin ]] && export PATH="$PYENV_ROOT/bin:$PATH"
eval "$(pyenv init - bash)"'

append_snippet_if_missing() {
  local file="$1"
  local marker="$2"
  if [ -f "$file" ] && grep -q "$marker" "$file"; then
    echo "    已在 $file 中找到 pyenv 設定，略過。"
  else
    echo "    將 pyenv 設定加入 $file ..."
    {
      echo ""
      echo "# >>> pyenv initialization >>>"
      echo "${PYENV_SNIPPET}"
      echo "# <<< pyenv initialization <<<"
    } >> "$file"
  fi
}

echo ">>> [5/5] 將 pyenv 啟動設定加入 shell 啟動檔..."

# ~/.bashrc（互動 shell）
append_snippet_if_missing "$HOME/.bashrc" "pyenv init - bash"

# ~/.profile（login shell）
append_snippet_if_missing "$HOME/.profile" "pyenv init - bash"

echo
echo "============================================================"
echo "pyenv 安裝與基本設定已完成。"
echo
echo "接下來請："
echo "  1) 開一個新的 shell 視窗，或在目前 shell 手動執行："
echo "       source ~/.bashrc"
echo
echo "  2) 用下列指令確認："
echo "       pyenv --version"
echo
echo "  3) 安裝 Python 版本範例："
echo "       pyenv install 3.11.9"
echo "       pyenv global 3.11.9"
echo "       python --version"
echo "============================================================"
