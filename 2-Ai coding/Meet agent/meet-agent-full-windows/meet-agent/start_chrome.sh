#!/usr/bin/env bash
# Plan B if Google refuses to sign in inside the automated window
# ("This browser or app may not be secure"):
#   1) ./start_chrome.sh            -> a normal Chrome window opens; sign in to Google there
#   2) python agent.py --cdp http://localhost:9222
PROFILE="${CHROME_PROFILE:-$HOME/.meet-agent/chrome-profile}"
PROFILE="${PROFILE/#\~/$HOME}"
mkdir -p "$PROFILE"
if [[ "$(uname)" == "Darwin" ]]; then
  open -na "Google Chrome" --args --remote-debugging-port=9222 --user-data-dir="$PROFILE" https://calendar.google.com
else
  google-chrome --remote-debugging-port=9222 --user-data-dir="$PROFILE" https://calendar.google.com >/dev/null 2>&1 &
fi
echo "Chrome started with remote debugging on port 9222 (profile: $PROFILE)."
echo "Sign in to Google in that window, then run:  python agent.py --cdp http://localhost:9222"
