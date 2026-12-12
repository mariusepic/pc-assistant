from pc_assistant.desktop.screen import Item, Monitor, Screen, desktop_box, format_items, number_items


def test_desktop_box():
    ms = [Monitor("DP-3", 0, 96, 1920, 1080), Monitor("DP-1", 1920, 96, 2560, 1440), Monitor("DP-2", 4480, 0, 1920, 1080)]
    assert desktop_box(ms) == (0, 0, 6400, 1536)


def test_format_and_find():
    s = Screen()
    s.items = [Item(1, "File", 10, 10, (0, 0, 20, 20), "DP-3"), Item(2, "Open File", 50, 10, (40, 0, 60, 20), "DP-3"),
               Item(3, "Save", 2000, 200, (1990, 190, 2010, 210), "DP-1")]
    txt = format_items(s.items)
    assert "-- DP-3 --" in txt and "[3] Save @2000,200" in txt
    assert [i.id for i in s.find("file")] == [1]          # exact match wins
    assert [i.id for i in s.find("open")] == [2]
    assert s.item(3).text == "Save"
    assert format_items([]) == "(nothing found on screen)"
    one = format_items([Item(1, "settings", 5, 5, (0, 0, 10, 10), "DP-1", "icon")])
    assert one == "[1] icon: settings @5,5"            # one monitor: no header


def test_numbers_stay_stable():
    first = number_items([Item(0, "7", 100, 100, (90, 90, 110, 110), "DP-1"),
                          Item(0, "1", 100, 200, (90, 190, 110, 210), "DP-1")], [])
    assert [i.id for i in first] == [1, 2]
    again = number_items([Item(0, "17", 300, 20, (280, 10, 320, 30), "DP-1"),     # new display text
                          Item(0, "7", 101, 99, (90, 90, 110, 110), "DP-1"),       # moved 1 px
                          Item(0, "1", 100, 200, (90, 190, 110, 210), "DP-1")], first)
    assert [(i.text, i.id) for i in again] == [("17", 3), ("7", 1), ("1", 2)]


def test_numbers_follow_position_when_label_changes():
    first = number_items([Item(0, "1", 100, 200, (90, 190, 110, 210), "DP-1")], [])
    again = number_items([Item(0, "number one", 101, 200, (90, 190, 110, 210), "DP-1", "icon")], first)
    assert again[0].id == first[0].id == 1
    assert (again[0].text, again[0].kind) == ("1", "text")     # text label survives a hover look
