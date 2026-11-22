// main.cpp - Romulus Router C++ server.
//
// Serves the Map Viewer web page and implements the four endpoints the page
// calls:
//   GET  /                -> the Map Viewer HTML page
//   POST /api/graph       -> build the road network from uploaded GeoJSON text
//   POST /api/route       -> snap start/end to nodes and find routes
//   POST /api/benchmark   -> compare k-d tree vs brute force over many queries
//   POST /api/places      -> load the named places for nearest-place search
//   POST /api/nearest     -> nearest place to a point, k-d tree vs brute force
//
// The web page does all the drawing; every graph, k-d tree, snapping, routing
// and timing calculation happens here so the comparison is measured in C++.

#include "http.hpp"
#include "json.hpp"
#include "geo.hpp"
#include "graph.hpp"
#include "places.hpp"

#include <fstream>
#include <sstream>
#include <mutex>
#include <chrono>
#include <iostream>
#include <string>
#include <cstdlib>
#include <cctype>
#include <algorithm>
#include <vector>

typedef std::chrono::high_resolution_clock Clock;

// Microseconds elapsed since `start` (timing code as in lecture 2).
static double microsSince(Clock::time_point start) {
    Clock::time_point end = Clock::now();
    std::chrono::duration<double, std::micro> elapsed = end - start;
    return elapsed.count();
}

// --------------------------------------------------------------------------
// The loaded graph and places. The server handles each connection on its own
// thread, so every handler locks g_mutex for as long as it uses these pointers.
// A new /api/graph (or /api/places) upload deletes the old object and stores
// the new one.
// --------------------------------------------------------------------------
static std::mutex g_mutex;
static Graph* g_graph = nullptr;
static PlaceIndex* g_places = nullptr;
static std::string g_htmlPath;

static http::Response jsonResponse(const json::Value& v, int status = 200) {
    http::Response r;
    r.status = status;
    r.contentType = "application/json";
    r.body = json::dump(v);
    return r;
}

static http::Response errorResponse(const std::string& msg, int status = 400) {
    json::Value v = json::Value::makeObject();
    v.set("error", msg);
    return jsonResponse(v, status);
}

// Build the JSON object for a snapped point: {nodeId, lat, lng, offsetMeters}.
static json::Value snapJson(const Graph& g, const NearestResult& nr) {
    json::Value v = json::Value::makeObject();
    v.set("nodeId", (double)nr.nodeId);
    v.set("lat", g.node(nr.nodeId).lat);
    v.set("lng", g.node(nr.nodeId).lng);
    v.set("offsetMeters", nr.distMeters);
    return v;
}

// Convert a path (node indices) into a GeoJSON LineString geometry object.
static json::Value pathGeometry(const Graph& g, const std::vector<int>& path) {
    json::Value geom = json::Value::makeObject();
    geom.set("type", "LineString");
    json::Value coords = json::Value::makeArray();
    for (size_t i = 0; i < path.size(); i++) {
        int id = path[i];
        json::Value pair = json::Value::makeArray();
        pair.push_back(g.node(id).lng); // GeoJSON is [lng, lat]
        pair.push_back(g.node(id).lat);
        coords.push_back(pair);
    }
    geom.set("coordinates", coords);
    return geom;
}

// Run one full routing query with the chosen nearest-node method and build the
// "run" object the front-end expects.
//
// useKd:  true = snap with the k-d tree, false = snap with brute force.
// repeat: how many times to repeat the lookup/search so timings are stable.
static json::Value runRouting(const Graph& g,
                              double startLat, double startLng,
                              double endLat, double endLng,
                              int alternatives, int repeat,
                              bool useKd, TravelMode mode) {
    json::Value run = json::Value::makeObject();

    // --- Nearest-node lookup, timed and repeated ---
    NearestResult snapStart, snapEnd;
    if (repeat < 1) repeat = 1;

    Clock::time_point t0 = Clock::now();
    for (int i = 0; i < repeat; i++) {
        if (useKd) {
            snapStart = g.nearestKd(startLat, startLng);
            snapEnd = g.nearestKd(endLat, endLng);
        } else {
            snapStart = g.nearestBrute(startLat, startLng);
            snapEnd = g.nearestBrute(endLat, endLng);
        }
    }
    double lookupTotalMicros = microsSince(t0);
    // Average per single lookup call (two lookups per repeat).
    double lookupMicrosAvg = lookupTotalMicros / (repeat * 2.0);

    if (snapStart.nodeId < 0 || snapEnd.nodeId < 0) {
        run.set("error", "Could not snap the points to the road network.");
        return run;
    }

    // --- Shared route search with alternatives, timed ---
    Clock::time_point t1 = Clock::now();
    std::vector<Graph::PathResult> paths = g.routes(snapStart.nodeId, snapEnd.nodeId, alternatives, mode);
    double searchMicros = microsSince(t1);

    if (paths.empty()) {
        run.set("error", "No route exists between these points on the loaded network.");
        return run;
    }

    run.set("snappedStart", snapJson(g, snapStart));
    run.set("snappedEnd", snapJson(g, snapEnd));

    json::Value routes = json::Value::makeArray();
    int rank = 1;
    for (size_t i = 0; i < paths.size(); i++) {
        const Graph::PathResult& p = paths[i];
        json::Value rt = json::Value::makeObject();
        rt.set("rank", (double)rank++);
        rt.set("geometry", pathGeometry(g, p.nodes));
        rt.set("distanceMeters", p.distanceMeters);
        rt.set("travelSeconds", p.travelSeconds);
        routes.push_back(rt);
    }
    run.set("routes", routes);

    run.set("lookupMicrosAvg", lookupMicrosAvg);
    run.set("searchMicros", searchMicros);
    run.set("totalMicros", lookupMicrosAvg + searchMicros);
    return run;
}

// --------------------------------------------------------------------------
// Endpoint handlers
// --------------------------------------------------------------------------

static http::Response handleGraph(const http::Request& req) {
    json::Value parsed;
    try {
        parsed = json::parse(req.body);
    } catch (const std::exception& e) {
        return errorResponse(std::string("The file is not valid JSON: ") + e.what());
    }

    // Build the new graph first (this is the slow part), without holding the lock.
    Graph* graph = new Graph();
    try {
        graph->build(parsed);
    } catch (const std::exception& e) {
        delete graph;
        return errorResponse(e.what());
    }

    json::Value out = json::Value::makeObject();
    out.set("nodes", (double)graph->nodeCount());
    out.set("edges", (double)graph->edgeCount());
    out.set("kdTreeBuildMs", graph->kdTreeBuildMs());
    out.set("speedInfoFound", graph->speedInfoFound());
    json::Value warnings = json::Value::makeArray();
    for (size_t i = 0; i < graph->warnings().size(); i++) warnings.push_back(graph->warnings()[i]);
    out.set("warnings", warnings);

    // Swap it in: delete the old graph and keep the new one.
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        delete g_graph;
        g_graph = graph;
    }
    return jsonResponse(out);
}

static http::Response handleRoute(const http::Request& req) {
    std::lock_guard<std::mutex> lock(g_mutex);
    Graph* graph = g_graph;
    if (!graph) return errorResponse("No road network loaded yet. Upload a GeoJSON file first.");

    json::Value body;
    try {
        body = json::parse(req.body);
    } catch (const std::exception& e) {
        return errorResponse(std::string("Bad request body: ") + e.what());
    }

    const json::Value* start = body.find("start");
    const json::Value* end = body.find("end");
    if (!start || !end || !start->find("lat") || !end->find("lat"))
        return errorResponse("Request must include start and end points with lat/lng.");

    double sLat = start->find("lat")->asNumber();
    double sLng = start->find("lng")->asNumber();
    double eLat = end->find("lat")->asNumber();
    double eLng = end->find("lng")->asNumber();

    std::string method = body.find("method") ? body.find("method")->asString("kdtree") : "kdtree";
    int alternatives = body.find("alternatives") ? (int)body.find("alternatives")->asNumber(3) : 3;
    int repeat = body.find("repeat") ? (int)body.find("repeat")->asNumber(1000) : 1000;
    if (alternatives < 1) alternatives = 1;
    if (alternatives > 10) alternatives = 10;

    // "mode": "walk" (default; uses footpaths + roads) or "drive" (roads only).
    std::string modeStr = body.find("mode") ? body.find("mode")->asString("walk") : "walk";
    TravelMode travel = (modeStr == "drive") ? DRIVE : WALK;

    json::Value out = json::Value::makeObject();
    out.set("speedInfoFound", graph->speedInfoFound());

    if (method == "brute") {
        out.set("brute", runRouting(*graph, sLat, sLng, eLat, eLng, alternatives, repeat, false, travel));
    } else if (method == "both") {
        json::Value kd = runRouting(*graph, sLat, sLng, eLat, eLng, alternatives, repeat, true, travel);
        json::Value brute = runRouting(*graph, sLat, sLng, eLat, eLng, alternatives, repeat, false, travel);
        out.set("kdtree", kd);
        out.set("brute", brute);

        // Lookup speedup = brute lookup time / k-d tree lookup time.
        const json::Value* kdLook = kd.find("lookupMicrosAvg");
        const json::Value* brLook = brute.find("lookupMicrosAvg");
        double speedup = 0.0;
        if (kdLook && brLook && kdLook->asNumber() > 0)
            speedup = brLook->asNumber() / kdLook->asNumber();
        out.set("lookupSpeedup", speedup);

        // sameResult: did both snap to the same nodes and find the same best route?
        bool same = true;
        const json::Value* ks = kd.find("snappedStart");
        const json::Value* bs = brute.find("snappedStart");
        const json::Value* ke = kd.find("snappedEnd");
        const json::Value* be = brute.find("snappedEnd");
        if (ks && bs && ke && be) {
            if (ks->find("nodeId")->asNumber() != bs->find("nodeId")->asNumber()) same = false;
            if (ke->find("nodeId")->asNumber() != be->find("nodeId")->asNumber()) same = false;
        } else {
            same = false;
        }
        out.set("sameResult", same);
    } else {
        out.set("kdtree", runRouting(*graph, sLat, sLng, eLat, eLng, alternatives, repeat, true, travel));
    }

    return jsonResponse(out);
}

static http::Response handleBenchmark(const http::Request& req) {
    std::lock_guard<std::mutex> lock(g_mutex);
    Graph* graph = g_graph;
    if (!graph) return errorResponse("No road network loaded yet. Upload a GeoJSON file first.");
    if (graph->nodeCount() == 0) return errorResponse("The loaded network has no nodes.");

    json::Value body;
    try {
        body = req.body.empty() ? json::Value::makeObject() : json::parse(req.body);
    } catch (...) {
        body = json::Value::makeObject();
    }
    int queries = body.find("queries") ? (int)body.find("queries")->asNumber(10000) : 10000;
    unsigned seed = body.find("seed") ? (unsigned)body.find("seed")->asNumber(1) : 1u;
    if (queries < 1) queries = 1;
    if (queries > 2000000) queries = 2000000;

    // Build the set of random query points inside the data's bounding box.
    double minLat = 1e18, maxLat = -1e18, minLng = 1e18, maxLng = -1e18;
    for (size_t i = 0; i < graph->nodeCount(); i++) {
        const Node& n = graph->node((int)i);
        if (n.lat < minLat) minLat = n.lat;
        if (n.lat > maxLat) maxLat = n.lat;
        if (n.lng < minLng) minLng = n.lng;
        if (n.lng > maxLng) maxLng = n.lng;
    }

    // Same seed -> same random points every time (as in lecture 2: srand/rand).
    std::srand(seed);
    std::vector<double> qLat(queries), qLng(queries);
    for (int i = 0; i < queries; i++) {
        qLat[i] = minLat + (maxLat - minLat) * ((double)std::rand() / RAND_MAX);
        qLng[i] = minLng + (maxLng - minLng) * ((double)std::rand() / RAND_MAX);
    }

    // --- k-d tree pass ---
    std::vector<int> kdResult(queries);
    Clock::time_point t0 = Clock::now();
    for (int i = 0; i < queries; i++) {
        kdResult[i] = graph->nearestKd(qLat[i], qLng[i]).nodeId;
    }
    double kdTotalMs = microsSince(t0) / 1000.0;

    // --- brute-force pass ---
    std::vector<int> bruteResult(queries);
    Clock::time_point t1 = Clock::now();
    for (int i = 0; i < queries; i++) {
        bruteResult[i] = graph->nearestBrute(qLat[i], qLng[i]).nodeId;
    }
    double bruteTotalMs = microsSince(t1) / 1000.0;

    // The two methods must agree on every query.
    int mismatches = 0;
    for (int i = 0; i < queries; i++) if (kdResult[i] != bruteResult[i]) mismatches++;

    double kdAvgMicros = (kdTotalMs * 1000.0) / queries;
    double bruteAvgMicros = (bruteTotalMs * 1000.0) / queries;
    double speedup = kdTotalMs > 0 ? bruteTotalMs / kdTotalMs : 0.0;

    json::Value out = json::Value::makeObject();
    out.set("queries", (double)queries);
    out.set("nodes", (double)graph->nodeCount());
    out.set("kdTreeTotalMs", kdTotalMs);
    out.set("kdTreeAvgMicros", kdAvgMicros);
    out.set("bruteTotalMs", bruteTotalMs);
    out.set("bruteAvgMicros", bruteAvgMicros);
    out.set("speedup", speedup);
    out.set("mismatches", (double)mismatches);
    out.set("kdTreeBuildMs", graph->kdTreeBuildMs());
    return jsonResponse(out);
}

// POST /api/places  {places:[{name, category, lat, lng}, ...]}
// Builds one k-d tree per category for nearest-place search.
static http::Response handlePlaces(const http::Request& req) {
    json::Value body;
    try { body = json::parse(req.body); }
    catch (const std::exception& e) { return errorResponse(std::string("Bad request body: ") + e.what()); }

    const json::Value* arr = body.find("places");
    if (!arr || !arr->isArray()) return errorResponse("Request must include a places array.");

    std::vector<PlaceIndex::Place> list;
    for (size_t i = 0; i < arr->arr->size(); i++) {
        const json::Value& v = (*arr->arr)[i];
        const json::Value* la = v.find("lat");
        const json::Value* lo = v.find("lng");
        if (!la || !lo || !la->isNumber() || !lo->isNumber()) continue;
        PlaceIndex::Place p;
        p.lat = la->asNumber();
        p.lng = lo->asNumber();
        if (!std::isfinite(p.lat) || !std::isfinite(p.lng)) continue;
        p.name = v.find("name") ? v.find("name")->asString() : "";
        p.category = v.find("category") ? v.find("category")->asString() : "";
        list.push_back(p);
        if (list.size() >= 500000) break;
    }

    // Build the new index first, without holding the lock, then swap it in.
    PlaceIndex* idx = new PlaceIndex();
    idx->build(list);
    json::Value out = json::Value::makeObject();
    out.set("count", (double)idx->places.size());
    out.set("buildMs", idx->buildMs);
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        delete g_places;
        g_places = idx;
    }
    return jsonResponse(out);
}

// POST /api/nearest  {lat, lng, category?, repeat?}
// Finds the nearest place with the k-d tree AND with a brute-force scan,
// timing both, so the page can show them side by side.
// Build the JSON for one nearest-place answer (place details, distance, time).
static json::Value nearestRunJson(const PlaceIndex& idx, int id, double micros, double lat, double lng) {
    const PlaceIndex::Place& p = idx.places[id];
    json::Value place = json::Value::makeObject();
    place.set("name", p.name);
    place.set("category", p.category);
    place.set("lat", p.lat);
    place.set("lng", p.lng);
    json::Value run = json::Value::makeObject();
    run.set("place", place);
    run.set("distanceMeters", geo::haversineMeters(lat, lng, p.lat, p.lng));
    run.set("lookupMicros", micros);
    return run;
}

static http::Response handleNearest(const http::Request& req) {
    std::lock_guard<std::mutex> lock(g_mutex);
    PlaceIndex* idx = g_places;
    if (!idx || idx->places.empty()) return errorResponse("No places loaded yet. Upload a file that has named places.");

    json::Value body;
    try { body = json::parse(req.body); }
    catch (const std::exception& e) { return errorResponse(std::string("Bad request body: ") + e.what()); }
    if (!body.find("lat") || !body.find("lng")) return errorResponse("Request must include lat and lng.");

    double lat = body.find("lat")->asNumber();
    double lng = body.find("lng")->asNumber();
    std::string cat = body.find("category") ? body.find("category")->asString("") : "";
    int repeat = body.find("repeat") ? (int)body.find("repeat")->asNumber(1000) : 1000;
    if (repeat < 1) repeat = 1;
    if (repeat > 100000) repeat = 100000;
    // Ignore places this close to the query point, so starting AT a place finds
    // the next-nearest one instead of the place itself.
    std::string startName = body.find("startName") ? body.find("startName")->asString("") : "";
    double skipM = body.find("excludeMeters") ? body.find("excludeMeters")->asNumber(2.0) : 2.0;
    if (!(skipM >= 0)) skipM = 0;
    if (skipM > 1000) skipM = 1000;

    // Also ignore the same building listed twice: same name within 100 m of the start.
    std::vector<int> excluded = idx->excludedAt(lat, lng, startName, skipM, 100.0);

    size_t candidates = idx->groupSize(cat);
    if (candidates == 0) return errorResponse("There are no places in that category.");

    // The sink keeps the compiler from skipping repeated identical lookups.
    volatile long sink = 0;
    int kdId = -1, brId = -1;

    Clock::time_point t0 = Clock::now();
    for (int i = 0; i < repeat; i++) { kdId = idx->nearestKd(cat, lat, lng, excluded); sink = sink + kdId; }
    double kdMicros = microsSince(t0) / repeat;

    Clock::time_point t1 = Clock::now();
    for (int i = 0; i < repeat; i++) { brId = idx->nearestBrute(cat, lat, lng, excluded); sink = sink + brId; }
    double brMicros = microsSince(t1) / repeat;

    if (kdId < 0 || brId < 0) return errorResponse("There is no other place of that type to find.");

    json::Value kd = nearestRunJson(*idx, kdId, kdMicros, lat, lng);
    json::Value br = nearestRunJson(*idx, brId, brMicros, lat, lng);
    // Two different places at exactly the same distance still count as agreeing.
    double dKd = kd.find("distanceMeters")->asNumber();
    double dBr = br.find("distanceMeters")->asNumber();

    json::Value out = json::Value::makeObject();
    out.set("kdtree", kd);
    out.set("brute", br);
    out.set("candidates", (double)candidates);
    out.set("skipped", (double)excluded.size());
    out.set("sameResult", kdId == brId || std::fabs(dKd - dBr) < 1e-6);
    out.set("speedup", kdMicros > 0 ? brMicros / kdMicros : 0.0);
    return jsonResponse(out);
}

// Serve the Map Viewer HTML page at "/".
static http::Response serveStatic(const http::Request& req) {
    if (req.path != "/" && req.path != "/index.html" && req.path != "/Map Viewer.html")
        return http::Response::make(404, "text/plain", "Not Found");

    std::ifstream in(g_htmlPath, std::ios::binary);
    if (!in) {
        return http::Response::make(500, "text/plain",
                                    "Could not open the HTML page at: " + g_htmlPath);
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    http::Response r;
    r.status = 200;
    r.contentType = "text/html; charset=utf-8";
    r.body = ss.str();
    return r;
}

int main(int argc, char** argv) {
    std::string host = "127.0.0.1";
    int port = 8080;
    g_htmlPath = "Map Viewer.html";

    // CLI: [port] [host] [--html path]
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--html" && i + 1 < argc) { g_htmlPath = argv[++i]; }
        else if (a == "--host" && i + 1 < argc) { host = argv[++i]; }
        else if (a == "--port" && i + 1 < argc) { port = std::atoi(argv[++i]); }
        else if (!a.empty() && std::isdigit((unsigned char)a[0])) { port = std::atoi(a.c_str()); }
        else host = a;
    }

    http::Server server;
    server.route("GET", "/", serveStatic);
    server.route("GET", "/index.html", serveStatic);
    server.route("GET", "/Map Viewer.html", serveStatic);
    server.route("POST", "/api/graph", handleGraph);
    server.route("POST", "/api/route", handleRoute);
    server.route("POST", "/api/benchmark", handleBenchmark);
    server.route("POST", "/api/places", handlePlaces);
    server.route("POST", "/api/nearest", handleNearest);
    server.setDefault(serveStatic);

    if (!server.listen(host, port)) {
        std::cerr << "Failed to bind " << host << ":" << port << "\n";
        return 1;
    }

    std::cout << "Romulus Router server listening on http://" << host << ":" << port << "\n";
    std::cout << "Serving page: " << g_htmlPath << "\n";
    std::cout << "Open the URL above in your browser, then load a GeoJSON road network.\n";
    server.run();
    return 0;
}