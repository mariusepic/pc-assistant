// PC Assistant panel widget: shows what the assistant heard, the step it is on and its answer.
// It reads $XDG_RUNTIME_DIR/pc-assistant/state.json (written by pc_assistant/status.py) through the
// "executable" data engine, because Qt 6 QML blocks XMLHttpRequest on file:// URLs.
import QtQuick
import QtQuick.Layouts
import org.kde.plasma.plasmoid
import org.kde.plasma.core as PlasmaCore
import org.kde.plasma.components 3.0 as PC3
import org.kde.plasma.plasma5support as P5Support
import org.kde.kirigami as Kirigami

PlasmoidItem {
    id: root

    property var st: null
    property real now: Date.now() / 1000
    readonly property bool busyState: st && ["listening", "working", "acting", "loading", "speaking"].indexOf(st.state) >= 0
    // the worker thread rewrites the file at least every 10 s (heartbeat): older than 30 s, or no
    // file, means the assistant (or its worker) is not running
    readonly property bool down: !st || now - st.ts > 30
    readonly property string stateName: down ? "down" : st.state
    readonly property color stateColor: ({
        "listening": "#e53935", "working": "#fb8c00", "acting": "#8e24aa", "loading": "#1e88e5",
        "speaking": "#43a047", "error": "#e53935", "down": Kirigami.Theme.disabledTextColor
    })[stateName] || Kirigami.Theme.textColor
    readonly property string compactText: {
        if (down) return "Assistant off"
        if (st.state === "listening") return "Listening…"
        if (st.state === "loading") return (st.heard ? "“" + st.heard + "” · " : "") + "loading Qwen4…"
        if (st.heard && (st.state === "working" || st.state === "acting"))
            return "“" + st.heard + "”" + (st.step ? "  →  " + st.step : "")
        if (st.state === "speaking" && st.answer) return st.answer
        return st.heard ? "“" + st.heard + "”" : "Hold Ctrl+Shift to talk"
    }

    preferredRepresentation: compactRepresentation
    toolTipMainText: down ? "PC Assistant is not running" : "PC Assistant: " + (st.label || st.state)
    toolTipSubText: down ? "" : (st.heard ? "You: " + st.heard : "") + (st.answer ? "\nAssistant: " + st.answer : "")

    P5Support.DataSource {
        id: reader
        engine: "executable"
        readonly property string cmd: "cat \"${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/pc-assistant/state.json\""
        connectedSources: [cmd]
        interval: 500
        onNewData: function (source, data) {
            root.now = Date.now() / 1000
            if (data["exit code"] !== 0) { root.st = null; return }
            try { root.st = JSON.parse(data.stdout) } catch (e) { /* half-written: keep the last one */ }
        }
    }

    P5Support.DataSource {
        id: runner
        engine: "executable"
        onNewData: function (source) { disconnectSource(source) }
        function run(cmd) { connectSource(cmd) }
    }

    compactRepresentation: MouseArea {
        Layout.minimumWidth: Kirigami.Units.gridUnit * 8
        Layout.preferredWidth: Kirigami.Units.gridUnit * 22
        Layout.maximumWidth: Kirigami.Units.gridUnit * 30
        Layout.fillHeight: true
        acceptedButtons: Qt.LeftButton | Qt.MiddleButton
        onClicked: function (m) {
            if (m.button === Qt.MiddleButton) runner.run("\"$HOME/.local/bin/pc-assistant-talk\"")
            else root.expanded = !root.expanded
        }

        RowLayout {
            anchors.fill: parent
            anchors.leftMargin: 2
            anchors.rightMargin: 2
            spacing: Kirigami.Units.smallSpacing

            Rectangle {
                Layout.preferredWidth: Kirigami.Units.iconSizes.small
                Layout.preferredHeight: Kirigami.Units.iconSizes.small
                radius: width / 2
                color: root.stateColor
                Kirigami.Icon {
                    anchors.centerIn: parent
                    width: parent.width * 0.75; height: width
                    source: "audio-input-microphone-symbolic"
                    color: "white"
                    isMask: true
                }
                SequentialAnimation on opacity {
                    running: root.stateName === "listening" || root.stateName === "working" || root.stateName === "acting"
                    loops: Animation.Infinite
                    onRunningChanged: if (!running) parent.opacity = 1
                    NumberAnimation { to: 0.4; duration: 500 }
                    NumberAnimation { to: 1.0; duration: 500 }
                }
            }
            PC3.Label {
                Layout.fillWidth: true
                text: root.compactText
                elide: Text.ElideRight
                maximumLineCount: 1
                opacity: root.stateName === "idle" || root.down ? 0.7 : 1
            }
        }
    }

    fullRepresentation: ColumnLayout {
        Layout.preferredWidth: Kirigami.Units.gridUnit * 28
        Layout.preferredHeight: Kirigami.Units.gridUnit * 24
        spacing: Kirigami.Units.smallSpacing

        RowLayout {
            Rectangle { width: 10; height: 10; radius: 5; color: root.stateColor }
            Kirigami.Heading {
                level: 4
                Layout.fillWidth: true
                text: root.down ? "Not running" : (root.st.label || root.st.state)
            }
            PC3.Button { text: "Talk"; icon.name: "audio-input-microphone"; onClicked: runner.run("\"$HOME/.local/bin/pc-assistant-talk\"") }
            PC3.Button { text: "Stop"; icon.name: "process-stop"; enabled: root.busyState; onClicked: runner.run("\"$HOME/.local/bin/pc-assistant-stop\"") }
        }

        Kirigami.Separator { Layout.fillWidth: true }

        GridLayout {
            columns: 2
            Layout.fillWidth: true
            visible: !root.down && !!root.st.heard
            PC3.Label { text: "Heard"; font.bold: true; Layout.alignment: Qt.AlignTop }
            PC3.Label {
                Layout.fillWidth: true; wrapMode: Text.Wrap
                text: root.st ? root.st.heard + (root.st.lang ? "  (" + root.st.lang + ")" : "") : ""
            }
            PC3.Label { text: "Doing"; font.bold: true; visible: !!(root.st && root.st.step); Layout.alignment: Qt.AlignTop }
            PC3.Label {
                Layout.fillWidth: true; wrapMode: Text.Wrap; visible: !!(root.st && root.st.step)
                text: root.st ? root.st.step : ""; font.family: "monospace"
            }
            PC3.Label { text: "Answer"; font.bold: true; visible: !!(root.st && root.st.answer); Layout.alignment: Qt.AlignTop }
            PC3.Label {
                Layout.fillWidth: true; wrapMode: Text.Wrap; visible: !!(root.st && root.st.answer)
                text: root.st ? root.st.answer : ""
            }
        }

        Kirigami.Heading { level: 5; text: "Earlier"; visible: hist.count > 1; opacity: 0.7 }
        PC3.ScrollView {
            Layout.fillWidth: true
            Layout.fillHeight: true
            ListView {
                id: hist
                clip: true
                spacing: Kirigami.Units.smallSpacing
                model: root.st && root.st.history ? root.st.history.slice(1) : []
                delegate: ColumnLayout {
                    width: ListView.view.width
                    spacing: 0
                    PC3.Label {
                        Layout.fillWidth: true; wrapMode: Text.Wrap; font.bold: true
                        text: modelData.t + "  “" + modelData.heard + "”"
                    }
                    PC3.Label {
                        Layout.fillWidth: true; wrapMode: Text.Wrap; opacity: 0.8
                        text: modelData.answer + (modelData.secs ? "  (" + modelData.secs + " s)" : "")
                    }
                }
            }
        }
        PC3.Label {
            Layout.fillWidth: true; opacity: 0.6; font.pointSize: Kirigami.Theme.smallFont.pointSize
            text: "Hold Left Ctrl+Shift to talk · Esc stops · middle-click the panel text to talk"
        }
    }
}
