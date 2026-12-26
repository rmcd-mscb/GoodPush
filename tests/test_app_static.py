"""The app's front end (app/static/js, ES modules): every import names an export of an existing module, the
page loads the entry module, and the package ships every file."""
import re
from pathlib import Path

import goodpush.app.server as server

STATIC = Path(server.__file__).with_name("static")
JS = STATIC / "js"
IMPORT = re.compile(r'^import \{([^}]*)\} from "([^"]+)";', re.M)
EXPORT = re.compile(r"^export (?:async function|function|class|const|let) ([\w$]+)", re.M)


def modules() -> list[Path]:
    return sorted(JS.rglob("*.js"))


def vendored() -> dict[Path, set[str]]:
    """static/vendor: third-party ES modules (minified); their names from the closing export{a as name, ...}."""
    out = {}
    for p in (STATIC / "vendor").glob("*.js"):
        block = p.read_text(encoding="utf-8").rsplit("export{", 1)[-1]
        out[p.resolve()] = {part.split(" as ")[-1].strip(" };\n") for part in block.split(",")}
    return out


def test_every_import_names_an_export_of_an_existing_module():
    exports = {p.resolve(): set(EXPORT.findall(p.read_text(encoding="utf-8"))) for p in modules()} | vendored()
    problems = []
    for p in modules():
        for names, target in IMPORT.findall(p.read_text(encoding="utf-8")):
            t = (p.parent / target).resolve()
            if not target.startswith(".") or t not in exports:
                problems.append(f"{p.relative_to(JS)}: no module {target}")
                continue
            for n in (x.strip() for x in names.split(",") if x.strip()):
                if n not in exports[t]:
                    problems.append(f"{p.relative_to(JS)}: {target} doesn't export {n}")
    assert not problems, problems


def test_vendored_libraries_are_the_released_files():
    """static/vendor is skipped by the pre-commit hooks: its files must stay byte for byte what was released
    (ECharts 6.1.0, dist/echarts.esm.min.js of the npm package; update the hash together with the file)."""
    import hashlib
    js = (STATIC / "vendor" / "echarts.esm.min.js").read_bytes()
    released = "28515f26aa57f87eb1e4ed4eb446927eaf329b5f5e02b4bfd4b0264fea40d1da"  # pragma: allowlist secret
    assert hashlib.sha256(js).hexdigest() == released
    assert (STATIC / "vendor" / "echarts.LICENSE").is_file() and (STATIC / "vendor" / "echarts.NOTICE").is_file()


def test_page_loads_the_entry_module_and_no_single_script_is_left():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    assert '<script type="module" src="js/main.js"></script>' in html
    assert not (STATIC / "app.js").exists()
    pages = [p for p in (JS / "pages").glob("*.js") if p.name != "page.js"]
    assert pages and all(re.search(r"^class \w+Page extends Page \{", p.read_text(encoding="utf-8"), re.M) for p in pages)


def test_the_wheel_ships_every_front_end_file():
    """What hatchling would put in the wheel (no build): every static file, the template and sync's .js."""
    from hatchling.builders.wheel import WheelBuilder
    project = Path(server.__file__).parents[3]
    shipped = {f.distribution_path.replace("\\", "/") for f in WheelBuilder(str(project)).recurse_included_files()}
    package = STATIC.parents[1]                                # the goodpush package
    wanted = [p for p in [*STATIC.rglob("*"), *(package / "templates").glob("*"), *(package / "sync").glob("*.js")]
              if p.is_file() and "__pycache__" not in p.parts]
    missing = [p for p in wanted if "goodpush/" + p.relative_to(package).as_posix() not in shipped]
    assert wanted and not missing, missing


def test_send_to_strava_copies_the_title_before_strava_opens():
    """The title goes on the clipboard before anything is awaited: once Strava's page opens this page loses the
    focus (and the click's activation) the browser's clipboard asks for. It says where the ride came from."""
    ride = (JS / "pages" / "ride.js").read_text(encoding="utf-8")
    send = ride.split("  async sendToStrava() {")[1].split("\n  }\n")[0]
    assert send.index("navigator.clipboard.writeText(this.stravaTitle(") < send.index("await ")
    assert "return `GoodPush - ${" in ride.split("  stravaTitle(a) {")[1].split("\n  }\n")[0]


def test_charts_smooth_with_the_recursive_exponential_filter_not_a_box():
    util = (JS / "util.js").read_text(encoding="utf-8")
    assert "export function expSmooth(arr, sigma)" in util and "export const boxSigma" in util
    for path in modules():
        text = path.read_text(encoding="utf-8")
        assert "boxSmooth" not in text and "smoothC" not in text, path.name
    for name in ("pages/ride.js", "dips.js"):
        assert "expSmooth(" in (JS / name).read_text(encoding="utf-8"), name


def test_ride_power_starts_raw_with_a_two_minute_smoothing_slider():
    ride = (JS / "pages" / "ride.js").read_text(encoding="utf-8")
    assert "  rideSmooth = 0;" in ride
    assert '<input type="range" id="smooth" min="0" max="120"' in ride


def test_session_buttons_dont_share_an_attribute_with_the_workout_profile():
    """The profile's bars carry data-m (minutes): the session window's Mark done / Skipped listener must not
    pick them up (a click on an interval sent its minutes as the status)."""
    session = (JS / "calendar" / "session.js").read_text(encoding="utf-8")
    listened = set(re.findall(r'querySelectorAll\("\[(data-[\w-]+)\]"\)', session))
    widgets = (JS / "widgets.js").read_text(encoding="utf-8")
    profile = set(re.findall(r'(data-[\w-]+)=', widgets.split("export function profileSVG")[1].split("\nexport ")[0]))
    assert listened and profile and not listened & profile


def test_header_and_favicon_use_the_logo_files():
    """The header draws logo.svg's #logo (its letters take the page's text colour), the tab icon is the bike."""
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    assert '<link rel="icon" href="mark.svg" type="image/svg+xml">' in html
    assert '<use href="logo.svg#logo"/>' in html
    logo = (STATIC / "logo.svg").read_text(encoding="utf-8")
    assert 'id="logo"' in logo and 'fill="currentColor"' in logo
    assert (STATIC / "mark.svg").is_file()


def test_the_guide_opens_in_the_browser_from_the_header_help_and_model():
    """The guide (the built docs, published online) is one click away: the header, Help and Model link to it in a
    new tab; Help and Model point at the model's own pages."""
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    help_js = (JS / "pages" / "help.js").read_text(encoding="utf-8")
    guide = re.search(r'export const GUIDE = "([^"]+)"', help_js).group(1)
    assert re.search(rf'<a class="[^"]*" href="{re.escape(guide)}" target="_blank" rel="noopener" title="The guide', html)
    assert f'<li><a href="{guide}" target="_blank" rel="noopener">' in html            # and in More, on a phone
    model_js = (JS / "pages" / "model.js").read_text(encoding="utf-8")
    assert 'import {GUIDE} from "./help.js";' in model_js
    for js in (help_js, model_js):
        assert '${GUIDE}model/overview.html" target="_blank" rel="noopener"' in js
    assert (Path(server.__file__).parents[3] / "docs" / "model" / "overview.html").is_file()


def test_the_stylesheet_is_built_from_the_pinned_tailwind_and_daisyui():
    """app.css is compiled from styles/app.css (python styles/build.py) and committed. daisyUI is vendored in
    styles/vendor (its 5.8.3 release files, byte for byte); Tailwind's CLI is pinned in styles/build.py. The
    committed app.css must come from those versions."""
    import hashlib
    styles = Path(server.__file__).parents[3] / "styles"
    released = {"daisyui.mjs": "b1e758e7a719ca213ec51b2ebcc58678dd5b79a845b2853cb8a7426b53680762",  # pragma: allowlist secret
                "daisyui-theme.mjs": "e3dc6a029c5e98dadb1eb108aa7559dfc6dbe35b0334677093ce044f93e3197c"}  # pragma: allowlist secret
    for name, sha in released.items():
        assert hashlib.sha256((styles / "vendor" / name).read_bytes()).hexdigest() == sha, name
    assert 'VERSION = "4.3.5"' in (styles / "build.py").read_text(encoding="utf-8")
    css = (STATIC / "app.css").read_text(encoding="utf-8")
    assert css.startswith("/*! tailwindcss v4.3.5 ") and "daisyUI 5.8.3" in css
    assert (STATIC / "vendor" / "tailwindcss.LICENSE").is_file() and (STATIC / "vendor" / "daisyui.LICENSE").is_file()


def test_utilities_win_over_the_apps_css_which_wins_over_daisyui():
    """styles/app.css: the app's own CSS is the layer utilities.app, after daisyUI's components (utilities.daisyui)
    and before Tailwind's utility classes (unlayered in utilities), so a utility in the markup wins over the app's
    CSS and the app's CSS still restyles daisyUI's .btn. daisyUI builds only the parts include: names."""
    src = (Path(__file__).parents[1] / "styles" / "app.css").read_text(encoding="utf-8")
    assert "@layer theme, base, components, utilities;\n@layer utilities.daisyui, utilities.app;\n" in src
    app = src.split("\n@layer utilities.app {\n", 1)[1]
    assert src.count("@layer utilities.app {") == 1 and app.rstrip().endswith("}   /* @layer utilities.app */")
    assert ":root { --radius: 14px; --nav-h: 64px }" in app and ".btn { --btn-color:var(--surface)" in app
    include = re.search(r"^  include: ([\w, ]+);$", src, re.M).group(1).split(", ")
    assert {"properties", "rootcolor", "scrollbar", "svg", "radius", "button"} <= set(include)   # the themes' base
    clash = {"card", "stack", "steps", "tab"}      # the app's own class names (its .loading, .status, .toast, .modal went)
    assert not clash & set(include) and "exclude:" not in src
    css = (STATIC / "app.css").read_text(encoding="utf-8")
    daisy, app_layer = css.index("@layer daisyui"), css.index("@layer utilities.app{")
    assert css.index("@layer utilities{") < daisy < app_layer                      # daisyUI first, then the app
    assert ".btn{" in css and ".tile{" in css[app_layer:]
    for unused in (".timeline{", ".toggle{", ".tab{", ".carousel{", ".drawer{"):
        assert unused not in css, unused


def test_the_apps_css_has_no_rule_for_a_tailwind_utility_name():
    """A utility in the markup (grid, grow, hidden ...) means only what Tailwind says: the app's CSS has no rule of its
    own for those names (its .grid had a 12 px gap, which every "grid" picked up; the gap is on .g2 / .g3 now)."""
    src = (Path(__file__).parents[1] / "styles" / "app.css").read_text(encoding="utf-8")
    app = re.sub(r"/\*.*?\*/", "", src.split("\n@layer utilities.app {\n", 1)[1], flags=re.S)
    names = set(re.findall(r"\.([a-zA-Z][\w-]*)", app))
    utilities = {"grid", "flex", "hidden", "block", "inline", "table", "contents", "relative", "absolute", "fixed", "sticky",
                 "static", "grow", "shrink", "truncate", "border", "rounded", "shadow", "ring", "container", "sr-only",
                 "visible", "invisible", "collapse", "italic", "underline", "uppercase", "transform", "transition",
                 "filter", "outline", "isolate", "inline-block", "inline-flex", "inline-grid", "flow-root", "resize"}
    assert not names & utilities, names & utilities


def test_the_theme_holds_the_apps_tokens_only():
    """@theme: 3 breakpoints (md where the phone's bottom bar ends: the CSS's max-width:760px), 8 text sizes, the
    theme colours by their own names (no Tailwind palette), 2 shadows; every colour token names a theme variable."""
    src = (Path(__file__).parents[1] / "styles" / "app.css").read_text(encoding="utf-8")
    theme = src.split("@theme {", 1)[1].split("}", 1)[0]
    assert re.findall(r"--breakpoint-(\w+): (\d+)px", theme) == [("sm", "441"), ("md", "761"), ("lg", "1001")]
    assert "@media (max-width:760px)" in src and "@media (min-width:761px)" in src
    sizes = [float(v) for v in re.findall(r"--text-[\w]+: ([\d.]+)px", theme)]
    assert len(sizes) == 8 and sizes == sorted(sizes)
    assert re.findall(r"--shadow-(\w+):", theme) == ["pop", "modal"]
    for reset in ("--breakpoint-*: initial;", "--text-*: initial;", "--shadow-*: initial;"):
        assert reset in theme
    colours = src.split("@theme inline {", 1)[1].split("}", 1)[0]
    assert "--color-*: initial;" in colours
    named = re.findall(r"--color-([\w-]+): var\(--([\w-]+)\);", colours)
    defined = set(re.findall(r"^\s*--([\w-]+):", src.split('name: "light"', 1)[1].split("}", 1)[0], re.M)) | \
        set(re.findall(r"--([\w-]+): #", src.split('name: "light"', 1)[1].split("}", 1)[0]))
    assert named and all(a == b and b in defined for a, b in named), named
    css = (STATIC / "app.css").read_text(encoding="utf-8")
    assert "--color-red-500" not in css and "--color-gray-" not in css


def test_every_page_spaces_with_utilities_not_inline_styles_or_layout_helpers():
    """Every page moved to Tailwind utilities: no inline margin / padding is left in index.html or js/ (inline styles
    stay for values the code works out, and a series' colour), and the old layout helpers .row, .spacer, .small,
    .muted, .g2 and .g3 are gone from the stylesheet and the markup."""
    found = []
    for p in [STATIC / "index.html", *modules()]:
        found += [f"{p.name}: {s}" for s in re.findall(r'style="([^"]*)"', p.read_text(encoding="utf-8")) if re.search(r"margin|padding", s)]
    assert not found, found
    src = (Path(__file__).parents[1] / "styles" / "app.css").read_text(encoding="utf-8")
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    helpers = ("row", "spacer", "small", "muted", "g2", "g3")
    assert not [h for h in helpers if re.search(rf"\.{h}(?![\w-])", src)]
    left = []
    for p in [STATIC / "index.html", *modules()]:
        for cls in re.findall(r'class="([^"]*)"', p.read_text(encoding="utf-8")):
            left += [f"{p.name}: {h}" for h in helpers if re.search(rf"(?<![\w:\[-]){h}(?![\w-])", cls)]
    assert not left, left


def test_the_shared_components_are_daisyuis():
    """The shared components are daisyUI's, named in the markup: buttons (btn-primary, btn-sm, btn-ghost, btn-circle,
    btn-error btn-outline), segmented rows (a join of btn join-item, btn-active), badges (chips and status pills),
    status dots, the spinner, the toast, dialogs (modal), fields (input, select, textarea, checkbox, range), the menu by
    the pointer and tables. The app's look stays, set through daisyUI's variables; its own CSS for them is gone.
    Cards and tiles stay the app's (daisyUI's card is a flex column); the top bar's: test_the_top_bar_is_daisyuis."""
    src = (Path(__file__).parents[1] / "styles" / "app.css").read_text(encoding="utf-8")
    include = set(re.search(r"^  include: ([\w, ]+);$", src, re.M).group(1).split(", "))
    used = {"button", "join", "badge", "status", "loading", "toast", "alert", "modal", "input", "select", "textarea",
            "checkbox", "range", "menu", "table"}
    assert used <= include, used - include
    code = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    gone = (r"\.seg\b", r"\.chip\b", r"\.status[ .]", r"\.led\b", r"\.spin\b", r"\.days\b", r"\.popmenu\b",
            r"dialog\.ask", r"\.ask-", r"\.modal-x\b", r"\.btn\.(primary|sm|ghost|circle|danger)\b", r"^\.loading\b",
            r"\.toast\.show", r"\.betachip\b", r"\.task \.tag\b", r"^input:is\(", r"^th, td")
    assert not [g for g in gone if re.search(g, code, re.M)], [g for g in gone if re.search(g, code, re.M)]
    old = re.compile(r"(?<![\w:\[-])(seg|chip|led|spin|popmenu|athitem-on)(?![\w-])")
    left, fields = [], []
    for p in [STATIC / "index.html", *modules()]:
        text = p.read_text(encoding="utf-8")
        for cls in re.findall(r'class="([^"]*)"', text):
            toks = cls.split()
            if "btn" in toks and {"primary", "sm", "ghost", "circle", "danger"} & set(toks):
                left.append(f"{p.name}: {cls}")
            left += [f"{p.name}: {cls}" for m in old.finditer(cls)]
        for tag in re.findall(r"<(?:input|select|textarea|table)\b[^>]*", text):
            if 'type="file"' not in tag and not re.search(r'class="(input|select|textarea|checkbox|range|table)\b', tag):
                fields.append(f"{p.name}: {tag[:60]}")
    assert not left, left
    assert not fields, fields
    controls, widgets = (JS / "controls.js").read_text(encoding="utf-8"), (JS / "widgets.js").read_text(encoding="utf-8")
    assert 'x.classList.toggle("btn-active", x === b)' in controls and 'export const MODAL = "modal modal-open z-40";' in controls
    assert 'export const BADGE = "badge badge-sm ' in widgets and "export const tone = (t) =>" in widgets
    css = (STATIC / "app.css").read_text(encoding="utf-8")
    for built in (".join{", ".badge{", ".status{", ".loading-spinner{", ".toast{", ".alert{", ".modal-box{", ".input{",
                  ".select{", ".textarea{", ".checkbox{", ".range{", ".menu{", ".table{"):
        assert built in css, built

def test_the_top_bar_is_daisyuis():
    """The top bar is daisyUI's navbar; its tabs are the app's pills on a laptop and daisyUI's dock (the bottom bar) on a
    phone, More a dropdown holding a menu; the athlete menu and the sync / Setup popovers are dropdowns (opened by
    code: Dropdown in controls.js), the athletes a menu; the sync icon's tip daisyUI's tooltip; the job chip's bar a
    progress. The app's CSS for them is gone; what's left is the tabs' look, More's items and the states set from JS.
    main.js still puts .on on the page's tab, and More lights up for a page under it."""
    src = (Path(__file__).parents[1] / "styles" / "app.css").read_text(encoding="utf-8")
    include = set(re.search(r"^  include: ([\w, ]+);$", src, re.M).group(1).split(", "))
    assert {"navbar", "dock", "dropdown", "menu", "tooltip", "progress"} <= include
    code = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    gone = ("top", "brand", "brandbtn", "brandlogo", "brandwho", "brandcaret", "athmenu", "athhead", "athitem", "athcheck",
            "athrow", "athdel", "athnote", "athadd", "topright", "guidelink", "themebtn", "xtra", "statusbar", "syncwrap",
            "sttip", "stpop", "strows", "strow", "task", "jbar")
    assert not [c for c in gone if re.search(rf"\.{c}(?![\w-])", code)], [c for c in gone if re.search(rf"\.{c}(?![\w-])", code)]
    assert ".tabs:has(.morepanel a.on) .morebtn" in code and "--tt-bg:var(--ink)" in code
    base = src.split("@layer base {", 1)[1].split("}\n}", 1)[0]
    assert ".menu { margin:0 }" in base                    # a <ul class="menu"> without the browser's list margin
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    tag = {i: re.search(rf'<\w+ class="([^"]*)"[^>]* id="{i}"', html).group(1).split() for i in
           ("topbar", "brand", "athmenu", "tabs", "more", "morepanel", "topright", "statusbar")}
    assert "navbar" in tag["topbar"] and "navbar-end" in tag["topright"]
    assert {"tabs", "max-md:dock"} <= set(tag["tabs"])
    for box in ("brand", "more", "statusbar"):
        assert {"dropdown", "dropdown-close"} <= set(tag[box]), box
    assert {"dropdown-content", "menu"} <= set(tag["morepanel"]) and "dropdown-content" in tag["athmenu"]
    assert html.count('class="max-md:hidden"') == 4 and html.count('class="dock-label"') == 9
    for hidden in ("tabs", "topright"):                    # Quit hides them: [hidden] wins over their display
        assert "[&[hidden]]:hidden" in tag[hidden], hidden
    old = re.compile(r"(?<![\w:\[-])(top|brand|brandbtn|xtra|topright|guidelink|themebtn|statusbar|syncwrap|sttip|"
                     r"strows?|task|chk|acts|athmenu|athitem|athrow|athdel|athhead|athnote|athadd|athcheck|jbar)(?![\w-])")
    left = []
    for p in [STATIC / "index.html", *modules()]:
        for cls in re.findall(r'class="([^"]*)"', p.read_text(encoding="utf-8")):
            left += [f"{p.name}: {m.group()}" for m in old.finditer(cls)]
    assert not left, left
    controls, main = (JS / "controls.js").read_text(encoding="utf-8"), (JS / "main.js").read_text(encoding="utf-8")
    assert "export class Dropdown {" in controls and 'box.classList.toggle("dropdown-close", !on);' in controls
    assert 'menu = new Dropdown("#more", "#morebtn");' in main
    assert 'document.querySelectorAll("#tabs a").forEach((a) => a.classList.toggle("on", ' in main
    athletes, status = (JS / "athlete_menu.js").read_text(encoding="utf-8"), (JS / "status_bar.js").read_text(encoding="utf-8")
    assert 'menu = new Dropdown("#brand", "#brandbtn");' in athletes and 'const MENU = "menu ' in athletes
    assert 'const HEAD = "menu-title ' in athletes and '" menu-active font-semibold"' in athletes
    assert 'const POP = "stpop dropdown-content ' in status and 'drop = new Dropdown("#statusbar");' in status
    assert '<span class="tooltip tooltip-bottom tooltip-end inline-flex">' in status and 'const TIP = "tooltip-content ' in status
    assert 'const JOB_BAR = "progress ' in (JS / "api.js").read_text(encoding="utf-8")
    css = (STATIC / "app.css").read_text(encoding="utf-8")
    for built in (".navbar{", ".navbar-end{", r".max-md\:dock{", ".dock-label{", ".dropdown{", ".dropdown-content{",
                  ".dropdown-top", ".dropdown-end", ".menu-title{", ".tooltip{", ".tooltip-content", ".tooltip-bottom",
                  ".tooltip-end", ".progress{", r".bg-bg\/88{", r".\[\&\[hidden\]\]\:hidden", r".max-sm\:inset-x-2{"):
        assert built in css, built


def test_the_top_bar_fits_from_a_narrow_phone_up():
    """The bar fits from a 320 px phone up, its parts never on top of each other: when it's short of room the brand
    gives way (the athlete's name cut short with an ellipsis, the logo narrower, down to 64 px) while the tabs and the
    right end keep their size. Below 1001 px (lg) the Guide link is left out (Help links to it; on a phone More does)
    and Quit is an icon; below 441 px the right end's gaps are 4 px."""
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    tag = {i: re.search(rf'<\w+ class="([^"]*)"[^>]* id="{i}"', html).group(1).split() for i in
           ("brand", "brandbtn", "brandwho", "tabs", "topright", "quitbtn")}
    assert {"flex", "min-w-0"} <= set(tag["brand"]) and not [c for c in tag["brand"] if "flex-none" in c]
    assert {"min-w-0", "shrink"} <= set(tag["brandbtn"])          # daisyUI's btn doesn't shrink on its own
    assert {"min-w-0", "truncate"} <= set(tag["brandwho"])
    assert re.search(r'<svg class="[^"]*\bmin-w-16\b[^"]*"[^>]*aria-label="goodpush"', html)
    assert "md:flex-none" in tag["tabs"]                          # on a laptop the tabs keep their width
    assert {"flex-none", "max-sm:gap-1"} <= set(tag["topright"])
    guide = re.search(r'<a class="([^"]*)" href="[^"]+" target="_blank" rel="noopener" title="The guide', html).group(1)
    assert "max-lg:hidden" in guide.split()
    assert "max-lg:btn-circle" in tag["quitbtn"]
    quit_ = re.search(r'<button [^>]*id="quitbtn".*?</button>', html).group()
    assert 'aria-label="Quit"' in quit_ and '<svg class="ico size-4.5 lg:hidden"' in quit_
    assert '<span class="max-lg:hidden">Quit</span>' in quit_
    css = (STATIC / "app.css").read_text(encoding="utf-8")
    for built in (r".md\:flex-none{", r".max-lg\:btn-circle{", r".max-lg\:hidden{", r".lg\:hidden{", r".max-sm\:gap-1{",
                  ".min-w-16{", ".truncate{", ".shrink{"):
        assert built in css, built

def test_questions_use_the_apps_dialog_not_the_browsers():
    """confirm() / prompt() / alert() stop the page and look like the browser, not the app: every question goes
    through Ask (controls.js), a <dialog> with a title and buttons that say what they do."""
    native = re.compile(r"(?<![\w.$])(?:window\.)?(?:confirm|prompt|alert)\(")
    method = re.compile(r"^  (?:async )?(?:confirm|prompt)\(\{.*\) \{$", re.M)        # Ask's own methods
    found = []
    for p in modules():
        code = re.sub(r"//.*$", "", method.sub("", p.read_text(encoding="utf-8")), flags=re.M)
        found += [f"{p.relative_to(JS)}: {m.group()}" for m in native.finditer(code)]
    assert not found, found
    controls = (JS / "controls.js").read_text(encoding="utf-8")
    assert "export const ask = new Ask();" in controls and "d.showModal();" in controls
    assert 'd.className = "modal";' in controls and 'class="${MODAL_BOX} max-w-110"' in controls   # daisyUI's modal
    css = (STATIC / "app.css").read_text(encoding="utf-8")                       # its styles built in
    assert ".modal[open]" in css and ".modal-box{" in css and ".modal-action{" in css


def test_the_sync_icon_is_two_arrows_not_a_cloud():
    """goodpush keeps everything on your computer: nothing in the app or the guide may look like a cloud (2026-11-27,
    the Today redesign's sync icon)."""
    status = (JS / "status_bar.js").read_text(encoding="utf-8")
    assert "export const syncIcon" in status and "const ARROWS" in status
    code = "\n".join(re.sub(r"//.*$", "", p.read_text(encoding="utf-8"), flags=re.M) for p in modules())
    words = re.findall(r"\bcloud\w*", re.sub(r"console\.cloud\.google\.com", "", code), flags=re.I)
    assert not words, words
    guide = Path(__file__).parents[1] / "srcdocs"
    said = [p.name for p in guide.rglob("*.md") if re.search(r"cloud icon", p.read_text(encoding="utf-8"), re.I)]
    assert not said, said


def test_the_status_bar_sync_page_and_setup_checklist_are_wired():
    """the top bar's sync icon and Setup pill (status_bar.js), the Sync page (#sync) and the links into Settings'
    sections."""
    main = (JS / "main.js").read_text(encoding="utf-8")
    assert "sync: syncPage" in main and 'id="statusbar"' in (STATIC / "index.html").read_text(encoding="utf-8")
    status = (JS / "status_bar.js").read_text(encoding="utf-8")
    keys = re.findall(r'\{key: "(\w+)", stage: "\w+", title:', status)
    assert keys == ["garmin", "history", "sync", "spikes", "curve", "athlete", "model", "races", "week", "planlook",
                    "rideapp", "firstride", "learn"]
    settings = (JS / "pages" / "settings.js").read_text(encoding="utf-8")
    from goodpush.config import SETTINGS                                       # settingsCard: one section each
    sections = set(re.findall(r'this\.section\("(\w+)"', settings)) | set(SETTINGS)
    links = set(re.findall(r"#settings/(\w+)", "".join(p.read_text(encoding="utf-8") for p in modules())))
    assert links and links <= sections, links - sections


def test_setup_walks_from_connecting_through_checking_to_the_season():
    """2026-12-10, from a tester: after the import, the checklist goes on to checking the data (sync, spikes, the
    power curve, the rider's details, the full model) and planning the season (races, the week, a ride app, reading
    a ride and a session). A task checked by eye opens its page with a bar at the bottom until "Looks right"."""
    status = (JS / "status_bar.js").read_text(encoding="utf-8")
    tasks = dict(re.findall(r'\{key: "(\w+)", stage: "(\w+)", title:', status))
    stages = re.findall(r'\["(\w+)", "[^"]+"\]', status.split("const STAGES = ", 1)[1].split(";", 1)[0])
    assert stages == ["connect", "check", "season", "ride"] and set(tasks.values()) == set(stages)
    looked = set(re.findall(r'this\.look\("(\w+)", "#', status))
    assert looked == {"sync", "spikes", "curve", "athlete", "races", "week", "planlook", "firstride", "learn"}
    for key in looked:                                    # each has what to look at and its ok button, done by it
        block = status.split(f'{{key: "{key}", stage:', 1)[1].split("\n      {key:", 1)[0]
        assert "look:" in block and " ok: " in block and f"!!ok.{key}" in block, key
    assert 'new Pref("setup_checked"' in status and 'new Pref("setup_checking"' in status
    assert 'data-look="${key}"' in status and 'data-ok="${t.key}"' in status
    assert 'id="setupcheck"' in (STATIC / "index.html").read_text(encoding="utf-8")
    # the pages the tasks open exist: the rides set aside, the reading guide
    rides = (JS / "pages" / "rides.js").read_text(encoding="utf-8")
    assert 'routeArg() === "flagged"' in rides and "set_aside=1" in rides
    assert '"#rides/flagged"' in status and '"#help/read"' in status
    help_ = (JS / "pages" / "help.js").read_text(encoding="utf-8")
    assert 'id="read"' in help_ and 'const ANCHORS = ["indoor", "outdoor", "read"]' in help_


def test_setup_ends_with_riding_the_plan_indoors_or_outdoors():
    """2026-12-12: after planning the season, the checklist goes on to riding it: look over the plan, a ride app, the
    first session (indoors or outdoors, each with its steps on Help), then reading the ride. The first session counts
    as ridden once a planned session is done."""
    status = (JS / "status_bar.js").read_text(encoding="utf-8")
    tasks = dict(re.findall(r'\{key: "(\w+)", stage: "(\w+)", title:', status))
    assert [k for k, st in tasks.items() if st == "ride"] == ["planlook", "rideapp", "firstride", "learn"]
    first = status.split('{key: "firstride", stage:', 1)[1].split("\n      {key:", 1)[0]
    assert '"#help/indoor", "Indoors"' in first and '"#help/outdoor", "Outdoors"' in first
    assert 'sessions().some((s) => s.status === "done")' in first
    help_ = (JS / "pages" / "help.js").read_text(encoding="utf-8")
    assert 'id="indoor"' in help_ and 'id="outdoor"' in help_
    assert help_.index("${this.indoor()}") < help_.index("${this.outdoor()}") < help_.index("${this.reading()}")
    indoor = help_.split("  indoor() {", 1)[1].split("\n  }\n", 1)[0]
    for k in ("▶ Ride it now", "Zwift / Incyclist file", "#settings/incyclist", "#settings/icu", "Send to Strava"):
        assert k in indoor, k
    outdoor = help_.split("  outdoor() {", 1)[1].split("\n  }\n", 1)[0]
    for k in ("Workout (.fit)", "Garmin/NewFiles", "#settings/icu"):
        assert k in outdoor, k
    widgets = (JS / "widgets.js").read_text(encoding="utf-8")       # the buttons Help names are the app's
    assert "▶ Ride it now" in widgets and ">Zwift / Incyclist file<" in widgets and ">Workout (.fit)<" in widgets


def test_today_steps_through_days_without_module_state():
    """#today/YYYY-MM-DD shows that day; the arrow keys and a swipe step through days (DaySteps: its state on the
    class, not a module-level variable)."""
    today = (JS / "pages" / "today.js").read_text(encoding="utf-8")
    assert "router.routeArg()" in today and "ISO_DAY.test(a)" in today
    assert "class DaySteps" in today and "new DaySteps().listen();" in today
    assert not re.findall(r"^(?:let|var) ", today, re.M)


def test_today_shows_its_why_and_steps_open_and_no_next_line():
    """2026-11-27: the verdict's Why starts open, the session's steps are shown (no fold), and the links to the next
    session and the week plan at the bottom are gone."""
    today = (JS / "pages" / "today.js").read_text(encoding="utf-8")
    assert 'id="todaywhy" open>' in today
    assert 'id="todaysteps"' in today and '<details class="dayfold" id="todaysteps"' not in today
    assert "nextline" not in today and "Week plan" not in today


# colour-vision simulation (Machado, Oliveira & Fernandes 2009, full severity) and OKLab (Ottosson 2020): published
# colour-science constants (the privacy check reads pairs of decimals as coordinates)
CVD = {"protan": [[0.152286, 1.052583, -0.204868],      # privacy: ok
                  [0.114503, 0.786281, 0.099216],       # privacy: ok
                  [-0.003882, -0.048116, 1.051998]],    # privacy: ok
       "deutan": [[0.367322, 0.860646, -0.227968],      # privacy: ok
                  [0.280085, 0.672501, 0.047413],       # privacy: ok
                  [-0.011820, 0.042940, 0.968881]],     # privacy: ok
       "tritan": [[1.255528, -0.076749, -0.178779],     # privacy: ok
                  [-0.078411, 0.930809, 0.147602],      # privacy: ok
                  [0.004733, 0.691367, 0.303900]]}      # privacy: ok
OKLAB_LMS = [[0.4122214708, 0.5363325363, 0.0514459929],     # privacy: ok
             [0.2119034982, 0.6806995451, 0.1073969566],     # privacy: ok
             [0.0883024619, 0.2817188376, 0.6299787005]]     # privacy: ok
OKLAB_LAB = [[0.2104542553, 0.7936177850, -0.0040720468],    # privacy: ok
             [1.9779984951, -2.4285922050, 0.4505937099],    # privacy: ok
             [0.0259040371, 0.7827717662, -0.8086757660]]    # privacy: ok


def oklab(hex_colour: str, sim=None):
    """a colour (#rrggbb) in OKLab, as seen with the colour-vision simulation `sim` (Machado 2009, full severity)."""
    import numpy as np
    c = np.array([int(hex_colour[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    rgb = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    rgb = np.clip(np.asarray(sim) @ rgb, 0, 1) if sim is not None else rgb
    return np.asarray(OKLAB_LAB) @ np.cbrt(np.asarray(OKLAB_LMS) @ rgb)


def contrast(a: str, b: str) -> float:
    """WCAG contrast ratio of two colours (#rrggbb)."""
    import numpy as np
    lum = []
    for h in (a, b):
        c = np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255
        lum.append(float(np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4) @ [0.2126, 0.7152, 0.0722]))
    return (max(lum) + 0.05) / (min(lum) + 0.05)


def test_red_amber_green_is_colour_blind_safe_everywhere():
    """every red / amber / green in the app is --good / --warn / --bad (verdicts, chips, the morning ovals, the sync
    icon and its lights; 2026-11-27). In each theme every pair stays apart for normal vision (OKLab Delta E x100 >= 15)
    and for protan, deutan and tritan vision (>= 8), and as text each keeps 4.5:1 on its own tint (--good-bg ...).
    The HTML report uses the same colours, and each morning oval carries its verdict in its label too."""
    import itertools
    import numpy as np
    css = (Path(__file__).parents[1] / "styles" / "app.css").read_text(encoding="utf-8")
    inks = re.findall(r"--good: (#\w{6}); --warn: (#\w{6}); --bad: (#\w{6});", css)
    tints = re.findall(r"--good-bg: (#\w{6}); --warn-bg: (#\w{6}); --bad-bg: (#\w{6});", css)
    assert len(inks) == len(tints) == 2
    for cols, bgs in zip(inks, tints):
        for a, b in itertools.combinations(cols, 2):
            assert 100 * np.linalg.norm(oklab(a) - oklab(b)) >= 15, (a, b)
            for name, sim in CVD.items():
                assert 100 * np.linalg.norm(oklab(a, sim) - oklab(b, sim)) >= 8, (name, a, b)
        assert all(contrast(ink, bg) >= 4.5 for ink, bg in zip(cols, bgs)), (cols, bgs)
    report = (Path(__file__).parents[1] / "src" / "goodpush" / "report" / "dashboard.py").read_text(encoding="utf-8")
    assert set(re.findall(r"--good:(#\w{6}); --bad:(#\w{6});", report)) == {(c[0], c[2]) for c in inks}
    assert "--mgreen" not in css
    widgets = (JS / "widgets.js").read_text(encoding="utf-8")
    assert 'const DOT = {green: "bg-good", amber: "bg-warn", red: "bg-bad"};' in widgets      # the morning ovals
    assert '${DOT[m.status] || "bg-line"}" role="img" title="${esc(t)}" aria-label="${esc(t)}"' in widgets


def test_the_physio_lines_take_their_zone_colours():
    """2026-11-27: the model's LT1 / CP / FTP / MAP / W′ / Pmax lines (Rider and Model pages) and their legends are
    coloured where their intensity lands on the zone colour map (util.js INTENSITY_COL), not the series colours; each
    stays visible as a line (3:1 on the chart surface) in both themes."""
    util = (JS / "util.js").read_text(encoding="utf-8")
    col = dict(re.findall(r'(\w+): "(--z\d)"', util.split("export const INTENSITY_COL = ", 1)[1].split("};", 1)[0]))
    assert col == {"lt1": "--z3", "cp": "--z4", "ftp": "--z4", "map": "--z5", "w_prime": "--z6", "pmax": "--z7"}
    model = (JS / "pages" / "model.js").read_text(encoding="utf-8")
    rider = (JS / "pages" / "rider.js").read_text(encoding="utf-8")
    for line in (model.split("const MODEL_Q", 1)[1].split("};", 1)[0], model.split("const READ_LINE", 1)[1].split("};", 1)[0],
                 rider.split("const PHYSIO_LINES", 1)[1].split("\n", 1)[0]):
        assert "INTENSITY_COL" in line and not re.search(r'"--s\d"', line), line
    assert "lines = PHYSIO_LINES" in rider.split("chartPhysio(", 1)[1].split("const series", 1)[0]   # the chart ...
    legend = next(x for x in rider.splitlines() if '<div class="legend">${PHYSIO_LINES.map(' in x)       # ... its legend
    assert "INTENSITY_COL.cp" in legend and "--s" not in legend
    assert "background:var(${qCol})" in model                                   # the readings chart's legend
    css = (Path(__file__).parents[1] / "styles" / "app.css").read_text(encoding="utf-8")
    surfaces = re.findall(r"--surface: (#\w{6});", css)
    zones = [dict(re.findall(r"--(z\d): (#\w{6})", z)) for z in re.findall(r"(--z1: #\w{6};.*)", css)]
    assert len(surfaces) == len(zones) == 2
    for surface, z in zip(surfaces, zones):
        assert all(contrast(z[c[2:]], surface) >= 3 for c in col.values()), (surface, z)


def test_calendar_is_styled_with_utilities_and_keeps_css_for_its_grid_only():
    """The Calendar moved to Tailwind utilities: its markup holds the page's layout, spacing and colours (whole class
    names, so the build finds them) and its old classes (.calchart, .caltools, .clipbar, .pr-row ...) are gone from the
    stylesheet. CSS stays for what follows states set from JS: the TSS chart's scroller, the week grid, the day cells
    and the sessions and rides in them (dragging, pasting), the week's totals. No inline spacing styles."""
    cal = {p.name: p.read_text(encoding="utf-8") for p in (JS / "calendar").glob("*.js")}
    src = (Path(__file__).parents[1] / "styles" / "app.css").read_text(encoding="utf-8")
    gone = ("calchart", "tssbox", "caltools", "goto", "away-list", "edit-row", "ev", "pr-row", "pr-what", "pr-was",
            "pr-new", "pr-btns", "prop", "clipbar", "season-tools", "season-edit")
    assert not [c for c in gone if re.search(rf"\.{c}\b", src)], [c for c in gone if re.search(rf"\.{c}\b", src)]
    assert "details.edit" not in src
    classes = " ".join(" ".join(re.findall(r'class="([^"]*)', js)) for js in cal.values())
    for c in (*gone, "row", "spacer", "small", "muted", "b-fields"):                   # utilities in their place
        assert not re.search(rf"(?<![\w:-]){c}(?![\w-])", classes), c
    for kept in (".tss-scroll {", ".cal-head, .wk {", ".cd.today {", ".pl.done {", ".cal.dragging .cd.over {",
                 ".cal.pasting .cd.fut", ".awaytag.sel {", ".ws b {", ".drag-ghost {"):
        assert kept in src, kept
    for name, js in cal.items():
        assert not re.search(r'style="[^"]*(margin|padding)', js), name
    assert 'export const ROW = "flex flex-wrap items-center gap-2.5";' in cal["calendar.js"]
    assert "[&[hidden]]:hidden" in cal["calendar.js"]           # the days-away bar: a utility's flex can't show it
    assert 'querySelectorAll(".card.proposal [data-goto]")' in cal["calendar.js"]    # the proposal card's rows only
    assert "group-hover:underline" in cal["session.js"]
    card = cal["session.js"].split("  proposalCard() {", 1)[1].split("\n  }\n", 1)[0]
    assert 'cursor-pointer" data-goto' not in card            # attributes beside the class, not spliced into it
    assert 'max-md:grid-cols-1 ${day[0]}"${day[1]}>' in card
    css = (STATIC / "app.css").read_text(encoding="utf-8")
    for built in (r".grid-cols-\[1fr_auto\]{", r".max-md\:grid-cols-1{", r".row-\[1\/span_2\]{", r".max-md\:row-auto{",
                  r".\[\&\[hidden\]\]\:hidden[hidden]{", r".max-md\:bottom-\[calc\(var\(--nav-h\)\+20px\)\]{", r".-translate-x-1\/2{", r".w-37\.5{", r".min-h-90{",
                  r".max-md\:h-\[calc\(100vh-360px-var\(--nav-h\)\)\]{", r".grid-cols-\[40px_minmax\(0\,1fr\)\]{"):
        assert built in css, built


def test_plan_and_the_shared_widgets_are_styled_with_utilities():
    """The Plan page and the pieces several pages use moved to Tailwind utilities: widgets.js (a session's steps and
    buttons, easier / harder, the morning signs and ovals, the workout profile's tip), builder.js (the workout builder)
    and charts.js (the selection panel, a chart's empty state). Their old classes (.ladder, .mornings, .mdot7, .signs,
    .proftip, .b-fields ...) are gone from the stylesheet, none of the layout helpers is left in their markup, and they
    write no inline spacing styles. CSS stays for the builder's timeline (placed from JS) and its chips."""
    files = {p.name: p.read_text(encoding="utf-8")
             for p in (JS / "pages" / "plan.js", JS / "widgets.js", JS / "builder.js", JS / "charts.js")}
    src = (Path(__file__).parents[1] / "styles" / "app.css").read_text(encoding="utf-8")
    gone = ("ladder", "lv", "unused", "weeks", "rep", "mornings", "mdots", "mdot7", "signs", "proftip", "b-palette",
            "b-sum", "b-fields", "b-text", "b-errs")
    assert not [c for c in gone if re.search(rf"\.{c}\b", src)], [c for c in gone if re.search(rf"\.{c}\b", src)]
    assert ".row.adjust" not in src
    classes = " ".join(" ".join(re.findall(r'class(?:Name = |=)"([^"]*)', js)) for js in files.values())
    for c in (*gone, "row", "spacer", "small", "muted", "g2", "g3", "adjust"):          # utilities in their place
        assert not re.search(rf"(?<![\w:-]){c}(?![\w-])", classes), c
    for name, js in files.items():
        assert not re.search(r'style="[^"]*(margin|padding)', js), name
    for kept in (".b-chip {", ".b-canvas {", ".b-bar {", ".b-rep {", ".b-ftp {", ".hrlim {", ".bar {"):
        assert kept in src, kept
    assert 'const LADDER = "grid grid-cols-[96px_1fr_84px] items-center gap-x-2.5 gap-y-1 py-1.5";' in files["plan.js"]
    assert '<div class="tiles grid-cols-[repeat(auto-fill,minmax(250px,1fr))]">' in files["plan.js"]
    assert 'this.box.className = "tip fixed z-50 bg-surface shadow-pop";' in files["widgets.js"]
    css = (STATIC / "app.css").read_text(encoding="utf-8")
    for built in (r".grid-cols-\[96px_1fr_84px\]{", r".opacity-55{", r".gap-1\.25{", r".\*\:py-0\.75>",
                  r".shadow-\[inset_0_0_0_1px_var\(--mring\)\]{", r".min-h-57\.5{", r".w-17\.5{", r".py-7\.5{"):
        assert built in css, built


def test_trend_reads_a_number_and_its_change_over_days():
    """trend.js (Trend): a day's number from the physio model's states and its change over n days, run in Node."""
    import json
    import shutil
    import subprocess
    import pytest
    node = shutil.which("node")
    if not node:
        pytest.skip("no Node.js")
    script = """globalThis.location = {hostname: "test"};
const {Trend} = await import("./trend.js");
const P = {date: ["2026-11-01", "2026-11-02", "2026-11-03", "2026-11-08"], cp: [200, 202, null, 207.4]};
const t = new Trend(P);
console.log(JSON.stringify([t.value("cp", "2026-11-08"), t.value("cp", "2026-11-11"), t.value("cp", "2026-11-12"),
  t.change("cp", "2026-11-08", 7), t.change("cp", "2026-11-08", 5), t.change("cp", "2026-11-08", 30),
  t.change("cp", "2026-11-10", 7), t.change("cp", "2026-11-12", 7),
  Trend.words(5.4), Trend.words(-2.6), Trend.words(0.4), Trend.words(0.04, 1), Trend.words(null)]));"""
    # (Node detects an ES module by its syntax since 22.7; --experimental-default-type is gone in Node 26)
    out = subprocess.run([node, "--input-type=module", "-e", script], cwd=JS,
                         capture_output=True, text=True, encoding="utf-8", check=True).stdout
    got = json.loads(out)
    assert got[:3] == [207.4, 207.4, None]          # a day up to 3 past the last state reads the last; later, none
    assert abs(got[3] - 7.4) < 1e-9 and got[4] is None and got[5] is None   # no number then (null, or before the first)
    assert abs(got[6] - 7.4) < 1e-9 and got[7] is None   # 2 days past the last state: 7 days back from that day
    assert got[8:] == [["+5", "up"], ["−3", "down"], ["±0", ""], ["±0", ""], ["–", ""]]


def test_today_shows_your_numbers_with_their_changes():
    """Today: LT1, CP · FTP, MAP, 20 min and W′ from the physio model (S.physio, p20 from the server), each with its
    7, 14 and 30-day change (Trend), below the morning strip; not for days ahead of the model."""
    today = (JS / "pages" / "today.js").read_text(encoding="utf-8")
    assert 'import {Trend} from "../trend.js";' in today and "const SPANS = [7, 14, 30];" in today
    for k in ('"lt1"', '"cp"', '"map"', '"p20"', '"w_prime"'):
        assert k in today.split("const NUMBERS = ", 1)[1].split(";", 1)[0]
    assert "${this.testLine(d)}\n      ${this.slump(d)}\n      ${this.numbers(d)}" in today and "T.index(d) < 0" in today
    numbers = today.split("  numbers(d) {", 1)[1].split("\n  }\n", 1)[0]
    assert "grid-cols-3 lg:grid-cols-5" in numbers and "grid-cols-[repeat(3,auto)]" in numbers     # 5 cells, 3 changes
    css = (STATIC / "app.css").read_text(encoding="utf-8")
    assert r".lg\:grid-cols-5" in css and r".grid-cols-\[repeat\(3\,auto\)\]" in css             # built in


def test_a_tests_verdict_on_its_ride_and_on_today():
    """models.physio.TestGain's verdict: a card on the test ride's page (thresholds with / without it, its best
    powers against the model's) and, on the test day and the day after, a line on Today linking to the ride."""
    today = (JS / "pages" / "today.js").read_text(encoding="utf-8")
    assert "${this.strip(d)}\n      ${this.testLine(d)}\n      ${this.slump(d)}\n      ${this.numbers(d)}" in today
    line = today.split("  testLine(d) {", 1)[1].split("\n  }\n", 1)[0]
    assert "S.test_gains" in line and "addDays(d, -1)" in line and "#ride/${encodeURIComponent(g.id)}" in line
    ride = (JS / "pages" / "ride.js").read_text(encoding="utf-8")
    assert "${a.test_gain ? this.testGainCard(a) : \"\"}" in ride
    card = ride.split("  testGainCard(a) {", 1)[1].split("\n  }\n", 1)[0]
    assert "G.why" in card and "Without the test" in card and "The model expected" in card
    server = (STATIC.parent / "server.py").read_text(encoding="utf-8")
    assert 'out["test_gain"] = TestGain.load(' in server and 'out["test_gains"] = [' in server


def test_today_asks_why_a_slump():
    """planning.readiness.SlumpCause on Today: what the plan takes it for, and your answer to change it"""
    today = (JS / "pages" / "today.js").read_text(encoding="utf-8")
    card = today.split("  slump(d) {", 1)[1].split("\n  }\n", 1)[0]
    assert all(k in card for k in ("s.ask", "s.usual_hours", 'b("flat"', 'b("busy"', 'b(""'))
    assert '{action: "slump_answer", value: b.dataset.v}' in today
    assert 'a == "slump_answer"' in (STATIC.parent / "server.py").read_text(encoding="utf-8")


def test_how_an_all_out_effort_went_is_on_its_ride():
    """models.effort_verdict's card: before the ramp's own, with the verdict, both readings and the earlier efforts"""
    ride = (JS / "pages" / "ride.js").read_text(encoding="utf-8")
    assert ride.index('${a.effort_verdict ? this.effortCard(a) : ""}') < ride.index('${a.ramp ? this.rampCard(a) : ""}')
    card = ride.split("  effortCard(a) {", 1)[1].split("\n  }\n", 1)[0]
    assert all(k in card for k in ("V.head", "V.why", "V.expected_w", "V.peak_hr", "V.stopped_early", "V.earlier"))
    server = (STATIC.parent / "server.py").read_text(encoding="utf-8")
    assert 'out["effort_verdict"] = effort_verdict(proj, acts, aid, res)' in server


def test_today_is_styled_with_utilities_and_has_no_css_of_its_own():
    """Today moved to Tailwind utilities (the first page): its markup holds the layout, spacing and colours (whole
    class names, so the build finds them), its old classes (.daycard, .verdict, .strip ...) are gone from the
    stylesheet, and it writes no inline spacing styles."""
    today = (JS / "pages" / "today.js").read_text(encoding="utf-8")
    src = (Path(__file__).parents[1] / "styles" / "app.css").read_text(encoding="utf-8")
    gone = ("dayhead", "daytitle", "dayarrow", "backtoday", "nudge", "daycard", "verdict", "daysession", "vword",
            "vbadge", "basis", "vwhy", "feel", "dayfold", "whybody", "eyebrow", "striptitle", "planline", "strip",
            "nextline", "todaynumbers", "chg")
    assert not [c for c in gone if re.search(rf"\.{c}\b", src)], [c for c in gone if re.search(rf"\.{c}\b", src)]
    classes = " ".join(re.findall(r'class="([^"$]*)', today))
    assert not [c for c in gone if re.search(rf"(?<![\w-]){c}(?![\w-])", classes)]
    assert 'const CIRCLE = {green: "bg-good-bg text-good", amber: "bg-warn-bg text-warn", red: "bg-bad-bg text-bad"};' in today
    assert "lg:grid-cols-[minmax(0,1fr)_minmax(0,1.15fr)]" in today and "grid-cols-3 lg:grid-cols-6" in today
    assert not re.search(r'style="[^"]*(margin|padding)', today)
    css = (STATIC / "app.css").read_text(encoding="utf-8")
    for built in (r".bg-good-bg", r".lg\:grid-cols-6", r".size-13", r".\*\:my-0\!", r".ico svg"):
        assert built in css, built


def test_the_ride_pages_are_styled_with_utilities_and_have_no_css_of_their_own():
    """Rides, Ride and the route (ride_map.js) moved to Tailwind utilities: their markup holds the layout, spacing and
    colours (whole class names, so the build finds them), their old classes (.ridegrid, .withhist, .sidehist, .ivsets,
    .chk, .map ...) are gone from the stylesheet, and they write no inline spacing styles. Kept: .sw (the Rider page
    has it too), and tr.pick / .maplink as hooks the code finds (no CSS)."""
    files = {n: (JS / n).read_text(encoding="utf-8") for n in ("pages/ride.js", "pages/rides.js", "ride_map.js")}
    src = (Path(__file__).parents[1] / "styles" / "app.css").read_text(encoding="utf-8")
    gone = ("ridegrid", "withhist", "sidehist", "histtip", "ivsets", "map", "pick")
    assert not [c for c in gone if re.search(rf"\.{c}\b", src)], [c for c in gone if re.search(rf"\.{c}\b", src)]
    assert not re.search(r"^\.chk\b|\.chk\.smooth|\.chk input|#rbody", src, re.M)
    assert ".sw {" in src and "tr.click { cursor:pointer }" in src            # shared with the Rider and Plan pages
    for name, js in files.items():
        classes = " ".join(re.findall(r'class(?:Name = |=)"([^"]*)', js))
        for c in (*gone[:-1], "row", "spacer", "small", "muted", "g2", "g3", "chk", "smooth", "side"):
            assert not re.search(rf"(?<![\w:-]){c}(?![\w-])", classes), (name, c)
        assert not re.search(r'style="[^"]*(margin|padding)', js) and "style.margin" not in js, name
    ride, rides, route = files.values()
    for js in (ride, rides):
        assert 'const ROW = "flex flex-wrap items-center gap-2.5";' in js
    assert 'const WITH_HIST = "grid grid-cols-[minmax(0,1fr)_90px] gap-1.5";' in ride
    assert 'tip.className = "tip right-[calc(100%+6px)] left-auto"' in ride           # the tip left of the bars
    assert '<tr class="pick cursor-pointer hover:*:bg-surface2"' in ride and 'querySelectorAll("tr.pick")' in ride
    assert 'class="selgrid lg:grid-cols-[minmax(0,1fr)_340px]"' in ride
    assert 'link.className = "maplink mt-1.5 text-sm";' in route and 'querySelectorAll(".maplink")' in route
    css = (STATIC / "app.css").read_text(encoding="utf-8")
    for built in (r".h-43\.75{", r".h-27\.5{", r".lg\:grid-cols-\[minmax\(0\,1fr\)_340px\]{", r".text-\(--s1\){",
                  r".right-\[calc\(100\%\+6px\)\]{", r":is(.hover\:\*\:bg-surface2:hover>*){", r".max-w-105{"):
        assert built in css, built


def test_the_model_page_answers_can_i_trust_it_at_the_top():
    """2026-11-27 Model page critique (reviews/model-page/README.md): one ranges verdict opens the page (no Ranges tile
    beside it to disagree with), predicted vs observed has titled axes over one range, the readings chart can take
    each source's bias out, chart kinds have shapes as well as colours, and the charts have a text alternative."""
    model = (JS / "pages" / "model.js").read_text(encoding="utf-8")
    charts = (JS / "charts.js").read_text(encoding="utf-8")
    assert 'tile("Ranges"' not in model and "rangesVerdict()" in model
    assert all(f'["Ranges: {w}' in model for w in ("none yet", "rough", "trustworthy"))
    effort = model.split('EChart.draw("mdEffort"', 1)[1].split("series:", 1)[0]
    assert all(k in effort for k in ("xDomain: [lo, hi]", "yDomain: [lo, hi]", "xName:", "yName:", "tick", "label:"))
    assert "yDomain" in charts.split("yRange(view) {", 1)[1].split("}", 1)[0]
    assert 'id="mdReadFair"' in model and "bias[n]" in model and "READ_NAME" in model
    assert all(f'"{s}"]' in model for s in ("diamond", "triangle")) and "symbol: s.shape" in charts
    assert 'box.setAttribute("role", "img")' in charts
    assert all(f'EChart.draw("{c}"' in model for c in ("mdEffort", "mdRead", "mdFatigue"))
    assert model.count("label: `") >= 3
    assert "j.stage || j.other" in model                         # keeps polling while a run started elsewhere goes on


def test_the_model_page_shows_todays_best_fit_before_any_ranges():
    """2026-11-28 Model page review: before a sampling run the verdict says today's numbers come from the best fit,
    so the page shows them (W' in kJ, as on the Rider page); the fatigue legend names "Planned" only when the plan's
    forecast draws that dashed line; the riding table's hint sits in its heading, not alone in the card."""
    model = (JS / "pages" / "model.js").read_text(encoding="utf-8")
    assert "if (!rows) return this.bestFitSection();" in model
    best = model.split("bestFitSection() {", 1)[1].split("\n  }\n", 1)[0]
    assert "Today, from the best fit" in best and "after a sampling run" in best and "/ 1000" in best
    fatigue = model.split("fatigueSection() {", 1)[1].split("\n  }\n", 1)[0]
    assert "this.fatiguePlanned() ?" in fatigue
    riding = model.split("ridingSection() {", 1)[1].split("\n  }\n", 1)[0]
    assert '<div class="card">${hint(' not in riding


def test_the_model_page_says_where_you_are_heading_and_what_the_fit_used():
    """2026-11-28 Model page ideas: today's numbers with their 6-week change and what the latest rides moved (a big
    move flagged), what the fit was given (days, rides, best powers, readings, rides set aside), the predicted vs
    observed chart in one sentence, and how fresh the LT1 / CP readings are, with a ramp test named when they're old."""
    model = (JS / "pages" / "model.js").read_text(encoding="utf-8")
    assert model.count("this.trendCell(k)") == 2 and model.count("${this.movedLine()}") == 2
    assert "const TREND_DAYS = 42;" in model and "const MOVED_BIG = 0.03;" in model and "const FRESH_DAYS = 42;" in model
    assert "${this.inputsCard()}" in model and "I.set_aside" in model
    assert 'id="mdEffortSay"' in model and '$("#mdEffortSay").textContent = this.effortSay(pick);' in model
    assert "${this.readingsFresh()}" in model and "a ramp test would add a fresh one" in model
    server = (Path(__file__).parents[1] / "src" / "goodpush" / "app" / "server.py").read_text(encoding="utf-8")
    assert "PhysioDiagnostics.set_aside(" in server


def test_the_intensity_colours_keep_their_order_in_both_themes():
    """--z1 (easy) is the navy / blue end and --z7 (hard) the yellow end in light and dark alike: cividis' order, as
    the Rider page's power over time (the highest power yellow; 2026-11-30, the other way round was wrong in both);
    text on a zone colour (--on-z*) stays readable on it."""
    css = (Path(__file__).parents[1] / "styles" / "app.css").read_text(encoding="utf-8")
    zones = [dict(re.findall(r"--(z\d): (#\w{6})", z)) for z in re.findall(r"(--z1: #\w{6};.*)", css)]
    on = [dict(re.findall(r"--on-(z\d): (#\w{6})", z)) for z in re.findall(r"(--on-z1: #\w{6};.*)", css)]
    assert len(zones) == len(on) == 2
    for z, t in zip(zones, on):
        r, g, b = (int(z["z1"][i:i + 2], 16) for i in (1, 3, 5))
        assert b > r + 40                                        # z1 blue
        r, g, b = (int(z["z7"][i:i + 2], 16) for i in (1, 3, 5))
        assert r > b + 60 and g > b + 60                         # z7 yellow
        assert all(contrast(t[k], z[k]) >= 4.5 for k in t), (z, t)


def test_the_model_page_shows_one_model_and_its_two_fits():
    """GoodPush issue 11: one card near the top, the best fit (when and how it was made, what it used, a link to reset
    it in Settings - no reset button on the Model page) beside the ranges (the verdict, which run on what data, its
    checks, the next refresh, the Run button), the backtest under both; Fitted to and Backtest leave the Status tiles;
    the fit's parameters folded below the sampler's details. Settings says Rebuild everything doesn't reset the model
    and calls the fresh fit Reset the model."""
    model = (JS / "pages" / "model.js").read_text(encoding="utf-8")
    page = model.split("\n  html() {", 1)[1]
    assert page.index("${this.fitsCard()}") < page.index('<p class="${GROUP}">What the model says about you</p>')
    assert page.index("${this.samplerSection()}") < page.index("${this.parametersSection()}")
    card = model.split("  fitsCard() {", 1)[1].split("\n  }\n", 1)[0]
    assert "One model, two fits" in card and '<div class="${FITS}">${best}${ranges}</div>' in card
    best, ranges = card.split("const best", 1)[1].split("const ranges", 1)   # simple first: one line each (Vincent,
    ranges, more = ranges.split("const bestMore", 1)                          # 2026-11-29), the rest under Details
    assert "${this.inputsCard()}" not in best and "${this.runCard.inner(D, V.state)}" in ranges and "V.short" in ranges
    assert "${this.inputsCard()}" in more and "${this.nextRefresh()}" in more and "${V.say}" in more
    assert ('id="mdFitsMore"${this.fitsMore.value ? " open" : ""}><summary class="w-max py-1 text-sm font-semibold '
            'group-open:mb-2.5">Details</summary>') in card
    assert '<div class="${FITS}">${bestMore}${rangesMore}</div>' in card and 'new Pref("md_fits_more", false)' in model
    assert '$("#mdFitsMore")?.addEventListener("toggle", (e) => this.fitsMore.set(e.target.open));' in model
    assert all("short:" in model.split(f'state: "{s}"', 1)[1][:30] or "short:" in model.split(f'state: "{s}"', 1)[1][:120]
               for s in ("none", "kept", "ok", "rough"))
    assert 'href="#settings/data">Reset the model</a>' in card and "physio_fresh" not in model
    assert "F.made" in card and "F.kind" in card and "G?.kind" in card and "G?.inputs" in card and "behind the best fit" in card
    assert all(f"{k}:" in model.split("const FIT_KIND", 1)[1].split("};", 1)[0] for k in ("update", "full", "fresh", "refresh"))
    status = model.split("  statusHtml(D", 1)[1].split("\n  }\n", 1)[0]
    assert 'tile("Fitted to"' not in status and 'tile("Backtest"' not in status and 'tile("Version"' in status
    assert "R.due_on" in model and "R.last_tried" in model and "R.every_days" in model
    assert '<button class="btn btn-sm${primary ? " btn-primary" : ""}" id="mdRunGo"' in model and ">Rebuild ranges</button>" in model
    assert "Run sampling + backtest" not in model                # (Vincent, 2026-11-29: a small button, named for what it does)
    params = model.split("  parametersSection() {", 1)[1].split("\n  }\n", 1)[0]
    assert '<details class="fold" id="mdParams">' in params and "p.prior_sd" in params and "p.group" in params
    settings = (JS / "pages" / "settings.js").read_text(encoding="utf-8")
    assert ">Reset the model</button>" in settings and "Fit the model from scratch" not in settings
    assert "model isn't reset" in settings and 'a sampling run on the\n        <a href="#model">Model</a> page' in settings
    # the second column set off by a line beside it (above it on a phone); the backtest under both, below a line
    assert "max-md:border-t max-md:pt-4 md:border-l md:pl-7" in model.split("const FIT_2ND = ", 1)[1].split(";", 1)[0]
    assert card.count('<div class="${FIT_2ND}">') == 2 and '<p class="mt-3.5 mb-0 pt-2.5 text-sm text-muted ${LINE}">${bt}</p>' in card


def test_the_model_page_is_styled_with_utilities_and_keeps_css_for_its_phone_tables():
    """The Model page moved to Tailwind utilities: its markup holds the layout, spacing and colours (whole class names,
    so the build finds them), its old classes (.mdfit, .mdmore, .rbar, .mdgroup ...) are gone from the stylesheet, and
    it writes no inline spacing styles nor fixed ones (those left are worked out: a bar's width, a series colour). CSS
    stays for its tables that become one card per row on a phone (.stacktable, .kv: each cell under its column's name)."""
    model = (JS / "pages" / "model.js").read_text(encoding="utf-8")
    src = (Path(__file__).parents[1] / "styles" / "app.css").read_text(encoding="utf-8")
    gone = ("mdfits", "mdfit", "mdsub2", "mdsum", "mdmore", "facts", "mdused", "mdreset", "mdbt", "mdv-head", "mdv-say",
            "mdpgroup", "mdgroup", "mdsub", "rbar", "status.gray", "legend .sym", "card.upd")
    assert not [c for c in gone if re.search(rf"\.{re.escape(c)}\b", src)], [c for c in gone if re.search(rf"\.{re.escape(c)}\b", src)]
    classes = " ".join(re.findall(r'class="([^"]*)', model))
    for c in (*gone, "row", "spacer", "small", "muted", "g2", "g3", "gray", "sym"):
        assert not re.search(rf"(?<![\w:-]){re.escape(c)}(?![\w-])", classes), c
    assert not re.search(r'style="[^"$]*(margin|padding)', model)
    assert not re.findall(r'style="[^"$]*"', model)                      # every inline style left has a ${...} value
    for kept in ("table.stacktable thead { display:none }", "table.stacktable td[data-label]::before { content:attr(data-label);",
                 "table.stacktable.kv td[data-label] { display:flex;", ".zbars.notes .zrow {"):
        assert kept in src, kept
    assert 'const ROW = "flex flex-wrap items-center gap-2.5";' in model
    assert '<details class="group ' in model and "group-open:mb-2.5" in model and "[&_b]:text-ink" in model
    assert 'none: ["Ranges: none yet", ""]' in model and '<span class="${PILL} ${tone(cls)}">${label}</span>' in model
    css = (STATIC / "app.css").read_text(encoding="utf-8")
    for built in (r".max-md\:border-t{", r".md\:pl-7{", r".gap-y-4\.5{", r".group-open\:mb-2\.5", r".\[\&_b\]\:text-ink b{",
                  r".\*\:py-0\.5", r".-mb-1\.5{", r".opacity-55{", r".-ml-px{", r".min-w-32\.5{", r".border-s2{", r".mr-1\.25{"):
        assert built in css, built


def test_fitness_rider_and_recovery_are_styled_with_utilities_and_have_no_css_of_their_own():
    """Fitness, Rider and Recovery moved to Tailwind utilities, with the training breaks (dips.js: the list and its
    filter) and the illness watch (markers.js: the 14-day strip; its chips also on Today, Ride,
    Settings and the session dialog). Their markup holds the layout, spacing and colours (whole class names, so the
    build finds them), their old classes (.daylist, .day, .cchip, .mtab, .mdot ...) are gone from the stylesheet, and
    they write no inline spacing: inline styles stay for colours and widths the code works out."""
    files = {n: (JS / n).read_text(encoding="utf-8") for n in
             ("pages/fitness.js", "pages/rider.js", "pages/recovery.js", "dips.js", "markers.js")}
    src = (Path(__file__).parents[1] / "styles" / "app.css").read_text(encoding="utf-8")
    gone = (r"\.daylist\b", r"\.day[\s.>{]", r"\.mini\b", r"\.istoday\b", r"\.cchip\b", r"\.dip\b", r"\.dipslist\b",
            r"#dipfilt\b", r"select\[data-dip\]", r"\.mtab\b", r"\.dcol\b", r"\.mdot\b", r"\.fired\b", r"\.nodata\b",
            r"\.old\b", r"\.tipnote\b", r"\.pos\b", r"\.neg\b", r"\.chart-note\b", r"\.popmenu \.small\b")
    assert not [g for g in gone if re.search(g, src)], [g for g in gone if re.search(g, src)]
    classes = re.sub(r"\$\{[^}]*\}", " ", " ".join(" ".join(re.findall(r'class="([^"]*)', js)) for js in files.values()))
    for c in ("row", "spacer", "small", "muted", "g2", "g3", "daylist", "day", "dd", "tt", "body", "cchip", "dipslist",
              "mtab", "dcol", "mdot", "fired", "nodata", "old", "tipnote", "sw"):
        assert not re.search(rf"(?<![\w:-]){c}(?![\w-])", classes), c
    for name, js in files.items():
        assert not re.search(r'style="[^"]*(margin|padding)', js), name
    for name in ("pages/fitness.js", "pages/rider.js", "dips.js", "markers.js"):
        assert 'const ROW = "flex flex-wrap items-center gap-2.5";' in files[name], name
    for name in ("pages/fitness.js", "pages/recovery.js", "dips.js"):
        assert 'const G2 = "grid items-start gap-3 md:grid-cols-2 *:mt-0";' in files[name], name
    dips, markers = files["dips.js"], files["markers.js"]
    head = dips.split("const BREAK_HEAD = ", 1)[1].split(";", 1)[0]       # a break's summary: the ink colour, not the
    assert "text-ink " in head and "[&::-webkit-details-marker]:hidden" in head   # accent every other summary takes
    assert 'const BREAK = "dip ' in dips and 'querySelectorAll("details.dip")' in files["pages/recovery.js"]   # a hook
    assert 'const DCOL_OLD = " max-md:hidden";' in markers                 # the strip's older week, not on a phone
    assert "style=" not in markers.split("  chipFor(cls, text) {", 1)[1].split("\n  }", 1)[0]
    css = (STATIC / "app.css").read_text(encoding="utf-8")
    for built in (r".grid-cols-\[52px_1fr_auto\]{", r".max-md\:hidden{", r".\[\&_b\]\:ml-0",
                  r".size-2\.25{", r".border-\[1\.5px\]{", r".min-w-37\.5{", r".rounded-\[3px\]{"):
        assert built in css, built


def test_settings_sync_help_and_sources_are_styled_with_utilities_and_have_no_css_of_their_own():
    """Settings (with its Diagnostics card), Sync, Help & feedback and Sources moved to Tailwind utilities: their markup
    holds the layout, spacing and colours (whole class names, so the build finds them), their old classes (.setsec,
    .maint, .synctable, .helprow, .diaggrid ...) are gone from the stylesheet, and they write no inline styles. A
    Settings section is a details.group: its title row's line, corners and chevron follow group-open:, and the code
    finds the sections, their bodies and the unsaved-changes mark by data- attributes."""
    files = {n: (JS / n).read_text(encoding="utf-8") for n in
             ("pages/settings.js", "pages/sync.js", "pages/help.js", "pages/sources.js", "diagnostics.js")}
    src = (Path(__file__).parents[1] / "styles" / "app.css").read_text(encoding="utf-8")
    gone = ("sethead", "setgroup", "setsec", "settitle", "setstat", "setdirty", "setbody", "maint", "avail", "steps3",
            "ph-dates", "upd", "flush", "tablewrap", "synctable", "stline", "helpacts", "helprow", "helplinks", "sources",
            "ol", "diaggrid", "diagpath", "tall")
    assert not [c for c in gone if re.search(rf"\.{c}\b", src)], [c for c in gone if re.search(rf"\.{c}\b", src)]
    classes = re.sub(r"\$\{[^}]*\}", " ", " ".join(" ".join(re.findall(r'class="([^"]*)', js)) for js in files.values()))
    for c in (*gone, "row", "spacer", "small", "muted", "g2", "g3", "num"):
        assert not re.search(rf"(?<![\w:-]){c}(?![\w-])", classes), c
    for name, js in files.items():
        assert "style=" not in js, name                     # nothing on these pages is worked out at run time
    settings = files["pages/settings.js"]
    for const in ('const ROW = "flex flex-wrap items-center gap-2.5";', 'const G3 = "grid gap-3 md:grid-cols-3 *:mt-0";',
                  'const G2 = "grid items-start gap-3 md:grid-cols-2 *:mt-0";'):
        assert const in settings, const
    for name in ("pages/sync.js", "diagnostics.js"):
        assert 'const ROW = "flex flex-wrap items-center gap-2.5";' in files[name], name
    section = settings.split("  section(id, title, status, body) {", 1)[1].split("\n  }\n", 1)[0]
    for part in ('<details class="${SECTION}" id="set-${id}" data-sec-id="${id}"', '<summary class="${SUMMARY} ${CHEVRON}">',
                 "data-dirty hidden>Unsaved changes</span>", 'data-body>${body}</div>'):
        assert part in section, part
    assert "group-open:after:-rotate-135" in settings and "[&::-webkit-details-marker]:hidden" in settings
    for hook in ('querySelectorAll("details[data-sec-id]")', 'querySelectorAll("details[data-sec-id][open]")',
                 'd.querySelector("[data-dirty]").hidden = false', 'd.querySelector("[data-body]").addEventListener("input"'):
        assert hook in settings, hook
    css = (STATIC / "app.css").read_text(encoding="utf-8")
    for built in (r".after\:rotate-45:after{", r".group-open\:after\:-rotate-135", r".group-open\:border-b",
                  r".hover\:bg-surface2\/60:hover{", r".\*\:bg-transparent", r".grid-cols-\[max-content_1fr\]{",
                  r".grid-cols-\[auto_1\.6fr_auto\]{", r".grid-cols-\[240px_1fr\]{", r".min-w-170{", r".max-h-105{",
                  r".grid-cols-\[repeat\(auto-fit\,minmax\(300px\,1fr\)\)\]{", r".wrap-anywhere{", r".\*\:my-0\.75",
                  r".leading-\[1\.6\]{"):
        assert built in css, built


def test_the_power_curve_colours_ignore_the_theme():
    """2026-11-27: the power-over-time durations (Rider page) take one cividis range in light and dark mode, the
    highest power (shortest duration) yellow at the top of the ramp."""
    rider = (JS / "pages" / "rider.js").read_text(encoding="utf-8")
    body = rider.split("  powerColour(s) {", 1)[1].split("\n  }", 1)[0]
    assert "theme" not in body and "prefers-color-scheme" not in body
    assert "(1 - a) * j / (POWER_S.length - 1)" in body                         # the last duration ends on 1: yellow
    assert re.search(r'HEAT_RAMP = \[.*"#fee838"\]', rider)


def test_the_rider_page_offers_every_duration_the_model_sees():
    """2026-12-22: power over time at each of the model's effort durations, the same list on the page and the server;
    the y axis fits the ones shown."""
    from goodpush.models.physio import PhysioInputs
    from goodpush.models.power_history import PowerHistory
    rider = (JS / "pages" / "rider.js").read_text(encoding="utf-8")
    picks = [int(s) for s in re.findall(r"\[(\d+), ", rider.split("const POWER_S = ", 1)[1].split("]];", 1)[0])]
    assert picks == sorted(PowerHistory.DURATIONS, reverse=True)                # long to short
    assert PowerHistory.DURATIONS == PhysioInputs.EFFORT_S
    assert "yExtra" not in rider.split("  chartPower(days) {", 1)[1].split("\n  }\n", 1)[0]


def test_the_rider_page_draws_the_power_duration_curve():
    """2026-12-10: the Rider page's classic power-duration curve on a log axis: all-time and 180-day bests (the state's
    power, results.json) and the model's curve today (/api/curve "today"), drawn again when /api/curve arrives."""
    rider = (JS / "pages" / "rider.js").read_text(encoding="utf-8")
    assert "${this.pdcSection()}" in rider and 'EChart.draw("pdcChart", {xType: "log"' in rider
    body = rider.split("  chartPDC() {", 1)[1].split("\n  }\n", 1)[0]
    for k in ("p.bests_all", "p.bests_180d", 'model("fresh")', 'model("tired")', "this.curve.data?.today"):
        assert k in body, k
    assert "this.chartCurve(); this.chartPDC();" in rider                       # /api/curve back: both charts
    server = (Path(__file__).parents[1] / "src/goodpush/app/server.py").read_text(encoding="utf-8")
    assert '"bests_180d"' in server                                               # in the app's state
    # 2026-12-11: a click opens the ride of the best nearest it, to mark a spike's power wrong
    assert "onPick," in body and "this.pdcPick(xs, x, away)" in body
    pick = rider.split("  pdcPick(xs, x, away) {", 1)[1].split("\n  }\n", 1)[0]
    assert "p.bests_180d?.[s], p.bests_all?.[s]" in pick and 'location.hash = "#ride/"' in pick


def test_at_your_hours_goes_to_the_hours_setting():
    """2026-11-30: "at your hours" (the Calendar's week totals, the Plan page's weeks) is a link to Settings > Plan >
    Hours per week; #settings/<section>/<setting> opens the section, centres that setting, focuses it and lights it."""
    cal = (JS / "calendar" / "calendar.js").read_text(encoding="utf-8")
    plan = (JS / "pages" / "plan.js").read_text(encoding="utf-8")
    settings = (JS / "pages" / "settings.js").read_text(encoding="utf-8")
    assert 'export const HOURS_SETTING = "#settings/plan/hours_per_week";' in cal
    for js in (cal, plan):
        assert re.search(r'<a class="[^"]*hrlim[^"]*" href="\$\{HOURS_SETTING\}"', js)
        assert '<span class="hrlim"' not in js and '<div class="s hrlim"' not in js
    assert '!e.target.closest("a") && e.target.closest(".ws")' in cal          # the week's own click leaves the link be
    assert 'const want = router.routeArg(), [secId, key] = want.split("/");' in settings
    jump = settings.split("  jumpTo(section, key) {", 1)[1].split("\n  }\n", 1)[0]
    assert '.setting[data-key="${k}"]' in jump and "CSS.escape(key)" in jump and ".focus(" in jump and '"lit"' in jump
    css = (STATIC / "app.css").read_text(encoding="utf-8")
    assert ".setting.lit{" in css and "a.hrlim{" in css


def test_a_base_or_build_dropped_on_the_calendar_is_one_3_plus_1_block():
    """2026-11-30: a Base or Build chip dropped on the Calendar makes a 4-week phase (was 6): with its cadence of 3
    loading weeks (season.PHASE_TYPES), that's 3 weeks on, 1 recovery week."""
    from goodpush.planning.season import PHASE_TYPES, Phase
    js = (JS / "calendar" / "season.js").read_text(encoding="utf-8")
    weeks = dict(re.findall(r"(\w+): (\d+)", js.split("const NEW_WEEKS = ", 1)[1].split("};", 1)[0]))
    for kind in ("base", "build"):
        assert int(weeks[kind]) == PHASE_TYPES[kind][1] + 1 == 4
        assert Phase(type=kind, start="2026-11-30", weeks=4).recovery_weeks == [3]


def test_fitness_has_all_data_stacked_under_the_pinned_load_chart():
    """2026-11-30: Fitness > All data: sleep, sleep score, HRV, resting HR, hours on the bike, TSS and the model (CP, LT1,
    MAP), each a small chart in the load chart's group "pmc" (one zoom and crosshair), under the load chart, which stays
    pinned (sticky from md up) while they scroll by; the server sends the day's wellness numbers with the load's."""
    fit = (JS / "pages" / "fitness.js").read_text(encoding="utf-8")
    ids = re.findall(r'\["(ad\w+)", "', fit.split("const ALL_DATA = ", 1)[1].split("];", 1)[0])
    assert ids == ["adSleep", "adScore", "adHrv", "adRhr", "adHours", "adTss", "adModel"]
    charts = fit.split("  chartAllData() {", 1)[1].split("\n  }\n", 1)[0]
    assert all(f'EChart.draw("{i}"' in charts for i in ids) and charts.count('group: "pmc"') == 3   # base, the weeks, the model
    assert "this.chartAllData();" in fit.split("  chartPMC(", 1)[1].split("\n  }\n", 1)[0]
    page = fit.split("  html() {", 1)[1]
    assert page.index('<div id="pmc" class="chart h-[210px]">') < page.index("${this.allDataHtml()}")
    assert '<div class="card md:sticky md:top-[calc(var(--nav-h)+8px)] md:z-5">' in page
    assert '<div id="pmcForm" class="chart xs h-[105px]">' in page      # the pinned charts kept small
    # the load chart sits in a selgrid beside the selection panel: All data uses the same columns, so the days line up
    all_data = fit.split("  allDataHtml() {", 1)[1].split("\n  }\n", 1)[0]
    assert '<div class="card selgrid"><div>' in all_data and "</div><aside></aside></div>" in all_data
    server = (Path(__file__).parents[1] / "src" / "goodpush" / "app" / "server.py").read_text(encoding="utf-8")
    pmc = server.split('out["pmc"] = _series(daily, days=None, cols=(', 1)[1].split("))", 1)[0]
    assert all(f'"{c}"' in pmc for c in ("sleep_h", "sleep_score", "hrv", "hrv_base_low", "hrv_base_high", "rhr", "rhr_base"))
    css = (STATIC / "app.css").read_text(encoding="utf-8")
    assert r".md\:sticky" in css and r".md\:z-5" in css and r".h-\[210px\]" in css and r".h-\[105px\]" in css


def test_fitness_click_on_the_line_opens_a_ride_in_a_band_its_numbers():
    """2026-11-30: a click on the load chart near the load / fatigue line opens that day's ride; away from it, inside
    a found climb / fall band, it selects the band and shows its numbers (headed by the band's label). charts.js hands
    onPick a second argument, away(v): pixels from the click to the value v; the form chart only opens rides."""
    charts = (JS / "charts.js").read_text(encoding="utf-8")
    fit = (JS / "pages" / "fitness.js").read_text(encoding="utf-8")
    assert "this.spec.onPick(x, away)" in charts and "convertToPixel({yAxisIndex: 0}, v) - py" in charts
    assert "select(range) {" in charts and "clear() { this.select(null); }" in charts
    assert "static LINE_PX = 12;" in fit
    assert "const onLine = !away || [s.ctl[k], s.atl[k]].some((v) => v != null && away(v) <= FitnessPage.LINE_PX);" in fit
    assert "dropMenu" not in fit and "Mark periods" not in fit and "label_period" not in fit   # no labelling (2026-12-01)
    assert "label: `${(CAUSE[q.cause] || [q.cause])[0]} in a ${q.days}-day break`" in fit   # a break: its numbers
    assert fit.count("this.panel().select(this.band.range);") == 2
    assert "onPick: (xv) => pick(xv)" in fit                       # the form chart: no band test, a click is a ride
    assert "const g = hits[(hits.indexOf(this.band?.src) + 1) % (hits.length || 1)];" in fit   # shortest first, then the next
    assert "const b = this.band?.range === r ? this.band : null;" in fit
    assert "<b style=\"color:var(${b.color})\">${esc(change)}</b>" in fit   # the change in the band's colour


def test_fitness_shows_the_load_trend_and_the_climb_review():
    """2026-11-30: the Trend toggle shades climbs / holds / falls (models.load_trend, via the server's LoadBands); a
    fold lists each climb with what it brought and the climb review's findings (models.climb_review)."""
    fit = (JS / "pages" / "fitness.js").read_text(encoding="utf-8")
    assert ">Trend</button>" in fit and "Load climbing" in fit
    assert "${this.climbsHtml(ins.climbs)}" in fit and "climbsHtml(c) {" in fit
    assert fit.count("r.end_jump == null") == 2 and fit.count("<th class=\"n\">Last wk</th>") == 2      # the end jump
    assert "${this.fallsHtml(ins.falls)}" in fit and "fallsHtml(f) {" in fit and "r.unplanned ?" in fit
    assert "${this.holdsHtml(ins.holds)}" in fit and "holdsHtml(h) {" in fit and "Sliding (stall)" in fit
    assert "fitGains" not in fit and "ins.progress" not in fit                    # Biggest gains: retired (2026-12-01)
    plan = (JS / "pages" / "plan.js").read_text(encoding="utf-8")
    cal = (JS / "calendar" / "calendar.js").read_text(encoding="utf-8")
    assert "push week" not in plan + cal and "PUSH_WEEK_TIP" not in plan + cal            # no push weeks (2026-12-01)
    assert "(c.findings || []).map((f) => `<p class=\"text-sm\">${esc(f)}</p>`)" in fit


def test_covered_charts_show_no_tooltips():
    """2026-12-01: the charts under the sticky load chart follow its pointer (a group) but show their tooltip only
    where they're on screen and not covered (ECharts' tips sit above everything); scrolling clears the tips."""
    charts = (JS / "charts.js").read_text(encoding="utf-8")
    assert "if (px == null || !this.seen(px, py)) { this.chart.dispatchAction({type: \"hideTip\"}); return; }" in charts
    assert "return this.box.contains(document.elementFromPoint(r.left + px, r.top + py));" in charts
    assert 'window.addEventListener("scroll", () => EChart.hideTips(), {passive: true});' in charts


def test_every_module_parses():
    """2026-12-01: a line break inside a string in one module stopped the whole app from loading (0.6.0); the checks
    above read names, not syntax. Node parses each module (ES module syntax) where it's installed: on PATH, or
    GOODPUSH_NODE; skipped without it."""
    import os
    import shutil
    import subprocess
    import pytest
    node = os.environ.get("GOODPUSH_NODE") or shutil.which("node")
    if not node:
        pytest.skip("node not found: set GOODPUSH_NODE to check the modules' syntax")
    bad = []
    for f in sorted(JS.rglob("*.js")):
        r = subprocess.run([node, "--experimental-default-type=module", "--check", str(f)],
                           capture_output=True, text=True, encoding="utf-8")
        if r.returncode:
            bad.append(f"{f.relative_to(JS)}: {(r.stderr.strip().splitlines() or ['?'])[0]}")
    assert not bad, "\n".join(bad)


def test_fitness_breaks_follow_the_trend_and_all_data_is_smoothed():
    """2026-12-01: the training breaks shade the load chart only with Trend on (with the climbs, holds and falls); the
    All data charts' daily readings are faint, with a line smoothed over about a week (Hale's filter, expSmooth)."""
    fit = (JS / "pages" / "fitness.js").read_text(encoding="utf-8")
    charts = (JS / "charts.js").read_text(encoding="utf-8")
    assert "drops = this.showGains.value ? dips.drops.data?.dips || [] : [];" in fit
    assert 'id="pmcGainsKey"' in fit and "training breaks, by cause</span></div>" in fit   # in the trend's legend
    assert "expSmooth(s[k] || [], boxSigma(FitnessPage.SMOOTH_DAYS))" in fit and "static SMOOTH_DAYS = 7;" in fit
    assert fit.count("...daily(") == 2 and fit.count("series: daily(") == 2         # sleep, score, HRV, resting HR
    assert "opacity: s.opacity ?? 1}" in charts                                      # a faint line
    assert fit.count('class="chart xs h-[90px]"') == 1                               # narrow: more of them on screen
    assert fit.count("positive: true") == 3 and "min: spec.positive ? Math.max(0, min) : min" in charts   # HRV can't be < 0
    assert "yMax: 100" in fit and "Math.min(spec.yMax, max)" in charts             # a score tops out at 100


def test_hours_and_tss_are_weekly():
    """2026-12-01: All data's hours on the bike and TSS are a week's totals (Monday to Sunday) as lines, a point
    mid-week; the week under way is a dashed last step with its total so far in the tooltip, headed by the week."""
    fit = (JS / "pages" / "fitness.js").read_text(encoding="utf-8")
    charts = (JS / "charts.js").read_text(encoding="utf-8")
    assert "weekly(s) {" in fit and "const w = this.weekly(s)" in fit and "(new Date(t).getDay() + 6) % 7" in fit
    assert 'this.weekLine(w, w.hours, css("--s1")' in fit and 'this.weekLine(w, w.tss, css("--s4")' in fit
    assert "open && i >= last - 1 ? v : null" in fit and "so far (${w.n[i]} of 7 days)" in fit
    assert "s.hours || []" not in fit and "s.tss || []" not in fit                  # no daily bars left
    assert "spec.tipHead ? spec.tipHead(xx)" in charts


def test_the_load_line_is_drawn_over_fatigue():
    """2026-12-01: the load chart draws fatigue (ATL) first, so the load (CTL) line is in front; its tooltip still
    lists load first (tipReverse)."""
    fit = (JS / "pages" / "fitness.js").read_text(encoding="utf-8")
    assert fit.index('name: "Fatigue (ATL)"},') < fit.index('name: "Load (CTL)"},')
    assert fit.index('name: "Fatigue, planned"') < fit.index('name: "Load, planned"')
    assert "select: this.pmcSel, tipReverse: true," in fit


def test_checkboxes_are_square_and_keep_their_tick_colour():
    """daisyUI's checkbox: a small one with its --radius-selector corner looks round, like a radio, so it gets a small
    corner; and the app's `color:inherit` on fields (its layer comes after daisyUI's) would paint the tick in the text
    colour instead of checkbox-primary's, so checkboxes are left out of it."""
    src = (Path(__file__).parents[1] / "styles" / "app.css").read_text(encoding="utf-8")
    assert "button, input:not(.checkbox), select { color:inherit }" in src
    assert not re.search(r"^button, input, select \{[^}]*color:inherit", src, re.M)
    assert re.search(r"^\.checkbox \{ border-radius:4px \}", src, re.M)
    css = (STATIC / "app.css").read_text(encoding="utf-8")
    assert "input:not(.checkbox)" in css and re.search(r"\.checkbox\{border-radius:4px\}", css)


def test_setup_lets_a_rider_choose_garmin_or_intervals_icu():
    """2026-12-09: the setup checklist's first step is Garmin or intervals.icu; each links to its key in Settings
    (#settings/keys/<garmin|icu>, a data-jump block), and saving the intervals.icu key can turn its pull on."""
    bar = (JS / "status_bar.js").read_text(encoding="utf-8")
    settings = (JS / "pages" / "settings.js").read_text(encoding="utf-8")
    assert 'href="#settings/keys/garmin"' in bar and 'href="#settings/keys/icu"' in bar
    assert "!!I.pull" in bar                                  # choosing intervals.icu finishes the step
    assert 'data-jump="garmin"' in settings and 'data-jump="icu"' in settings
    assert "[data-jump=" in settings.split("  jumpTo(section, key) {", 1)[1].split("\n  }\n", 1)[0]
    assert '{action: "icu_key", key: k, pull}' in settings
    assert 'section: "intervals_icu", values: {pull: on}' in settings


def test_settings_hides_life_events_and_days_away_stay_on_the_calendar():
    settings = (JS / "pages" / "settings.js").read_text(encoding="utf-8")
    cards = re.findall(r"toml\(\[([^\]]*)\]\)", settings)
    assert cards and all('"events"' not in c for c in cards)
    assert "Life events" not in (JS / "markers.js").read_text(encoding="utf-8")
    cal = (JS / "calendar" / "calendar.js").read_text(encoding="utf-8")
    assert 'id="calaway"' in cal and "awayDays.awayModal()" in cal


def test_week_focus_on_plan_and_calendar():
    """Each week says what it trains: the Plan page's week tiles (with what each type works) and the Calendar's week
    totals (the types, the words in its tip), from the plan's weeks (Scheduler.week_focus) via the calendar data."""
    widgets = (JS / "widgets.js").read_text(encoding="utf-8")
    plan = (JS / "pages" / "plan.js").read_text(encoding="utf-8")
    cal = (JS / "calendar" / "calendar.js").read_text(encoding="utf-8")
    assert "export const focusText" in widgets and 'vo2max: "your aerobic ceiling"' in widgets
    assert "this.focusLine(w)" in plan and "Focus: ${esc(what)}" in plan
    assert "this.CAL.focus" in cal and "focusText(fo, false)" in cal
    assert '"focus": {w["week"]: w["focus"]' in Path(server.__file__).read_text(encoding="utf-8")
