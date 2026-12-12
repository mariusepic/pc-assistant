from pc_assistant.desktop.screen import Item, Monitor, Screen, desktop_box, format_items


def test_desktop_box():
    ms = [Monitor("DP-3", 0, 96, 1920, 1080), Monitor("DP-1", 1920, 96, 2560, 1440), Monitor("DP-2", 4480, 0, 1920, 1080)]
    assert desktop_box(ms) == (0, 0, 6400, 1536)


def test_format_and_find():
    s = Screen()
    s.items = [Item(1, "File", 10, 10, (0, 0, 20, 20), "DP-3"), Item(2, "Open File", 50, 10, (40, 0, 60, 20), "DP-3"),
               Item(3, "Save", 2000, 200, (1990, 190, 2010, 210), "DP-1")]
    txt = format_items(s.items)
    assert "-- monitor DP-3 --" in txt and "[3] Save  @2000,200" in txt
    assert [i.id for i in s.find("file")] == [1]          # exact match wins
    assert [i.id for i in s.find("open")] == [2]
    assert s.item(3).text == "Save"
    assert format_items([]) == "(no text found on screen)"
