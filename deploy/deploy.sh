#!/usr/bin/env bash
# Deploy the AI Telegram FAQ Chatbot to a small VPS (systemd).
# Usage: ./deploy.sh <host>  (host must have the repo at /opt/ai-telegram-faq-chatbot)
set -euo pipefail
HOST="${1:?usage: deploy.sh <host>}"
APP_DIR=/opt/ai-telegram-faq-chatbot

ssh "$HOST" "cd $APP_DIR && git pull --ff-only && python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt"
# A broken push must not go live: test first, restart only if green.
ssh "$HOST" "cd $APP_DIR && .venv/bin/python -m unittest discover -s tests"
ssh "$HOST" "sudo cp $APP_DIR/deploy/ai-telegram-faq-bot.service /etc/systemd/system/ && sudo systemctl daemon-reload && sudo systemctl enable --now ai-telegram-faq-bot && sudo systemctl restart ai-telegram-faq-bot"
ssh "$HOST" "sudo systemctl is-active --quiet ai-telegram-faq-bot || { echo 'Service failed to start:'; sudo systemctl status ai-telegram-faq-bot --no-pager; exit 1; }"
echo "Deployed and running."
