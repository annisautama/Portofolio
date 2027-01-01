const P = "The problem", E = "The evidence", V = "The value", N = "The plan";

module.exports = {
  project: "projects/other-applied-ml/mobility/jakarta-walk-to-transit",
  title: "How Far Is Your Walk to the Bus or Train in Jakarta? Business Briefing",
  footer: "Jakarta walk to transit",
  appendix: false,
  slides: [
    {
      type: "cover",
      title: "Most Jakartans live near a bus stop. Few can walk to a BRT or train station",
      subtitle: "Walking access to Transjakarta, KRL, MRT and LRT, measured along 22,000 km of real streets for 10.4 million residents",
      date: "January 2027",
      note: "Code, data sources and tests: github.com/annisautama/Portofolio  ·  Not affiliated with Transjakarta",
    },
    {
      type: "summary", sec: P, title: "Executive summary: the first kilometre is where access is missing",
      stats: [
        { value: "86 %", label: "within 10 minutes of any stop", sub: "the Mikrotrans (JakLingko) feeder routes reach deep into neighbourhoods", tone: "blue" },
        { value: "19 %", label: "within 10 minutes of BRT or rail", sub: "15 % from the BRT alone, 6 % from rail alone; 10 % for an older walker", tone: "bad" },
        { value: "1.5 ×", label: "the walk against the map", sub: "23 % of residents look within 10 minutes on a map but are not on foot" },
      ],
      rec: "**Use:** target feeder routes, pedestrian crossings and pick-up points where the walk to a fast line is long for many people, street by street.",
    },
    {
      type: "cards", sec: P, title: "A map says 500 metres. The walk says otherwise",
      cards: [
        { kicker: "Barriers", head: "You cannot walk through", body: "Rivers, rail lines, toll roads and gated estates force detours that straight-line buffers ignore.", foot: "**Measured:** along every street" },
        { kicker: "Two networks", head: "Feeder or trunk line", body: "7,634 stops, but only 536 BRT stops and 92 rail stations carry fast, frequent service.", foot: "**Measured:** to each network apart" },
        { kicker: "People", head: "Who lives where", body: "Access matters where people live, on a 30-metre population grid, for an average and an older walker.", foot: "**Measured:** share of residents" },
      ],
      cardH: 3.4,
      callout: "**The question:** how many residents can walk to a BRT or train station within 10 minutes, and where is that walk missing?",
    },
    {
      type: "flow", sec: P, title: "From open data to a walking time for every resident",
      steps: [
        { head: "Streets", body: "Overture Maps: 326,372 nodes, 409,231 edges; toll roads dropped" },
        { head: "Stops", body: "Official Transjakarta GTFS; 92 KRL, MRT and LRT stations" },
        { head: "Walk", body: "Multi-source shortest path from every street node to the nearest stop" },
        { head: "Residents", body: "10.36 M people on a 30 m grid, joined to the street network" },
        { head: "App", body: "Click any point: the reachable streets light up, offline" },
      ],
      accent: 2,
      callout: "Walking speeds: 1.25 m/s for an average walker, 0.91 m/s for an older pedestrian, from the published literature.",
    },
    {
      type: "wide", sec: E, title: "1 · Walking access across Jakarta, street by street",
      image: "outputs/figures/01_walk_maps.png", figH: 3.2,
      caption: "Walk along streets to the nearest stop: a BRT or rail station (left) and any stop (right).",
      takeaways: [
        { value: "14.5 %", text: "Of residents are beyond 10 minutes of any stop; 27.4 % for an older walker" },
        { value: "81.3 %", text: "Are beyond 10 minutes of a BRT or rail station; 89.6 % for an older walker" },
        { value: "+4 pp", text: "Rail lifts the share within 10 minutes of a fast line from 15 % to 19 %" },
      ],
    },
    {
      type: "split", sec: E, title: "2 · The walk is half as long again as the map suggests",
      image: "outputs/figures/03_detour.png", figW: 6.6,
      caption: "Walk along streets against the straight line, residents more than 200 m from a BRT or rail station.",
      points: [
        "Median detour **1.5 ×** the straight line; **2.5 ×** or more for one resident in ten",
        "**23 %** of residents look within 10 minutes of a station on a map, but are not on foot",
        "Straight-line buffers, the usual way to draw a catchment, overstate access",
      ],
    },
    {
      type: "table", sec: E, title: "3 · The gap is largest in North, East and West Jakarta",
      table: { head: ["City", "Residents (M)", "Beyond 10 min of BRT", "Beyond 10 min of BRT or rail", "Beyond 10 min of any stop"],
               align: ["l", "r", "r", "r", "r"], widths: [0.24, 0.14, 0.2, 0.24, 0.18], rowH: 0.46,
               rows: [["Jakarta Pusat", "0.8", "59.8 %", "49.0 %", "3.9 %"], ["Jakarta Selatan", "2.2", "84.5 %", "78.8 %", "10.2 %"], ["Jakarta Barat", "2.7", "86.7 %", "84.2 %", "17.0 %"],
                      ["Jakarta Timur", "2.9", "86.5 %", "85.1 %", "13.0 %"], ["**Jakarta Utara**", "**1.8**", "**90.7 %**", "**89.2 %**", "**23.8 %**"]] },
      callout: "**In North Jakarta almost a quarter of residents are more than 10 minutes from any stop at all.** Rail helps most in Central and South Jakarta (MRT, KRL).",
    },
    {
      type: "split", sec: V, title: "Who can use this, and for what decision",
      image: "outputs/figures/04_app.png", figW: 7.0,
      caption: "The web app: click any point and the streets reachable on foot within the time budget light up.",
      heading: "The question the map answers",
      points: [
        "**Transit planners:** where would a new feeder route or a pedestrian bridge shorten the walk for the most people?",
        "**Ride-hailing and ojek operators:** where is the first kilometre missing, so short feeder trips are likely?",
        "**Property and retail:** which sites are truly within walking distance of a station?",
      ],
      size: 13.5,
    },
    {
      type: "proven", sec: N, title: "What is measured, and what is assumed",
      rows: [
        ["Street network, 22,065 km", "Overture Maps, release 2026-12-16.0", "Measured"],
        ["Stop locations and BRT routes", "Official Transjakarta GTFS, November 2026", "Measured"],
        ["Where residents live", "High Resolution Settlement Layer, 30 m grid", "Modelled"],
        ["Walking speed, constant along the walk", "Published design values", "Assumed"],
        ["Crossings, pavements, stairs to BRT bridges, heat and rain", "Not in the data", "Not modelled"],
      ],
      callout: "Real walks are longer than these: the results are a floor on the access problem, not a ceiling.",
    },
    {
      type: "next", sec: N, title: "Next step: rank the fixes by residents served",
      provide: ["Candidate feeder routes, crossings or pick-up points", "Entrances of stations (not only their centre)", "A planning counterpart"],
      get: ["Residents brought within 10 minutes by each candidate", "A ranked list of fixes, by city", "The web app with the candidates switched on"],
      trust: "**Why trust it.** Open data anyone can check (Overture Maps, official GTFS, HRSL), walking distances along real streets rather than circles on a map, and the code tested in CI.",
      path: "projects/other-applied-ml/mobility/jakarta-walk-to-transit",
    },
    {
      type: "closing", sec: N, path: "projects/other-applied-ml/mobility/jakarta-walk-to-transit",
      skills: [
        { head: "Geospatial analysis", body: "A walkable street graph of 409,231 edges from Overture Maps" },
        { head: "Network routing", body: "Multi-source shortest paths for every resident in one pass" },
        { head: "Open data", body: "GTFS, OpenStreetMap and a 30 m population grid, joined with care" },
        { head: "Product", body: "An offline web app that routes in the browser when you click" },
        { head: "Indonesian context", body: "Transjakarta, JakLingko, KRL, MRT and LRT, city by city" },
        { head: "Honesty about data", body: "What is measured, modelled, assumed and not modelled, in one table" },
      ],
    },
  ],
};
