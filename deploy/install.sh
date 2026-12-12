#!/bin/sh
# Install the launchers, user unit and login autostart. Needs the user in the `input` group.
set -e
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p ~/.local/bin ~/.config/systemd/user ~/.config/autostart
install -m755 "$here"/bin/* ~/.local/bin/
install -m644 "$here/pc-assistant.service" ~/.config/systemd/user/
install -m644 "$here/autostart/pc-assistant.desktop" ~/.config/autostart/
systemctl --user daemon-reload
echo "Installed. Start now with: pc-assistant-start"
