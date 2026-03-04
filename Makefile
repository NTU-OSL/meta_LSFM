SHELL := /usr/bin/env bash
.SHELLFLAGS := -eu -o pipefail -c

BRANCH := $(shell git branch --show-current 2>/dev/null || git rev-parse --abbrev-ref HEAD 2>/dev/null)
REMOTE := origin

.PHONY: pull push _check-clean _check-remote _check-upstream _ahead-behind

# 1) 確認工作樹乾淨（避免覆蓋未提交變更）
_check-clean:
	@test -z "$$(git status --porcelain)" || { echo "✗ 工作樹非乾淨，請先 commit/stash"; exit 1; }

# 2) 確認遠端存在
_check-remote:
	@test -n "$$(git remote get-url $(REMOTE) 2>/dev/null || echo)" || { \
	  echo "✗ 尚未設定遠端 '$(REMOTE)'（git remote add origin <URL>）"; exit 1; }

# 3) 確認本地分支有追蹤 upstream
_check-upstream:
	@git rev-parse --abbrev-ref --symbolic-full-name @{u} >/dev/null 2>&1 || { \
	  echo "✗ 本地分支未綁定 upstream，請先執行：git push -u $(REMOTE) $(BRANCH)"; exit 1; }

# 4) 顯示 ahead/behind（供訊息或條件判斷使用）
_ahead-behind:
	@ahead=$$(git rev-list --count @{u}..HEAD); behind=$$(git rev-list --count HEAD..@{u}); \
	echo "↗ ahead: $$ahead, ↙ behind: $$behind";

# 拉取：先 fetch --prune，再僅快轉更新
pull: _check-clean _check-remote
	@echo "→ fetch 最新狀態（含 prune）"
	@git fetch $(REMOTE) --prune --tags
	@echo "→ 僅快轉更新（分叉則中止）"
	@git pull --ff-only $(REMOTE) $(BRANCH) || { \
	  echo "✗ 無法快轉（本地與遠端分叉）。請先 rebase 或手動處理衝突後再試。"; exit 2; }

# 推送：若本地落後 upstream，一律拒推；需先 pull
push: _check-clean _check-remote _check-upstream
	@ahead=$$(git rev-list --count @{u}..HEAD); behind=$$(git rev-list --count HEAD..@{u}); \
	if [ "$$behind" -ne 0 ]; then \
	  echo "✗ 本地落後 $$behind 提交；請先 make pull"; exit 2; \
	fi; \
	echo "✓ 本地未落後，準備推送（ahead=$$ahead）"
	@git push $(REMOTE) $(BRANCH)
