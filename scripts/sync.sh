#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."

AUTO_YES=0
if [ "$1" = "-y" ]; then
  AUTO_YES=1
  shift
fi
MESSAGE="$1"

if [ ! -d .git ]; then
  git init -b main
fi

if [ -z "$(git config user.email)" ]; then
  read -r -p "Your name for commits: " NAME
  read -r -p "Your email for commits (use the email on your GitHub account): " EMAIL
  git config user.name "$NAME"
  git config user.email "$EMAIL"
fi

BRANCH=$(git symbolic-ref --short HEAD)

if ! git remote get-url origin >/dev/null 2>&1; then
  echo "No GitHub remote set yet."
  read -r -p "Paste your repo URL (https://github.com/USER/REPO.git): " URL
  git remote add origin "$URL"
fi

echo
echo "Changed files:"
git status --short
echo

if [ -n "$(git status --porcelain)" ]; then
  if [ -z "$MESSAGE" ]; then
    read -r -p "Commit message: " MESSAGE
  fi
  git add -A
  git commit -m "$MESSAGE"
else
  echo "Nothing new to commit."
fi

if git ls-remote --exit-code --heads origin "$BRANCH" >/dev/null 2>&1; then
  git pull --rebase --autostash origin "$BRANCH"
  echo
  echo "Commits that will be sent to GitHub:"
  git log --oneline "origin/$BRANCH..HEAD"
else
  echo
  echo "Commits that will be sent to GitHub (first upload of $BRANCH):"
  git log --oneline
fi
echo

if [ "$AUTO_YES" -ne 1 ]; then
  read -r -p "Send these to GitHub? [y/N] " ANSWER
  if [ "$ANSWER" != "y" ] && [ "$ANSWER" != "Y" ]; then
    echo "Stopped. Nothing was sent."
    exit 0
  fi
fi

git push -u origin "$BRANCH"
echo "Done."
