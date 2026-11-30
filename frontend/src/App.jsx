
import { useState, useEffect } from "react";
import {
  Activity,
  Orbit,
  LayoutDashboard,
  Radio,
  AlertTriangle,
  ChartNoAxesCombined,
  Settings,
  Bell,
  ChevronDown,
  Satellite,
  ArrowUpRight,
  CircleDot,
} from "lucide-react";
import {
  AreaChart,
  Area,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
} from "recharts";
import TelemetryMonitor from "./components/TelemetryMonitor";
import AnomaliesMonitor from "./components/AnomaliesMonitor";
import PerformanceMonitor from "./components/PerformanceMonitor";
import "./index.css";

const navigation = [
  { name: "Overview", icon: LayoutDashboard },
  { name: "Telemetry", icon: Radio },
  { name: "Anomalies", icon: AlertTriangle },
  { name: "Performance", icon: ChartNoAxesCombined },
];

function App() {
  const [spacecraft, setSpacecraft] = useState("SMAP");
  const [activePage, setActivePage] = useState("Overview");
  const [overviewChannel, setOverviewChannel] = useState("");
  const [overviewTelemetry, setOverviewTelemetry] = useState([]);
  const [overviewLoading, setOverviewLoading] = useState(false);
  const [overviewError, setOverviewError] = useState("");
  const [overviewChannelCount, setOverviewChannelCount] = useState(0);
  const [datasetAnomalyCount, setDatasetAnomalyCount] = useState(0);

  useEffect(() => {
    async function fetchStatistics() {
      try {
        const [smapResponse, mslResponse] = await Promise.all([
          fetch("http://127.0.0.1:8000/channels?spacecraft=SMAP"),
          fetch("http://127.0.0.1:8000/channels?spacecraft=MSL"),
        ]);

        const smap = await smapResponse.json();
        const msl = await mslResponse.json();
        const selected = spacecraft === "SMAP" ? smap : msl;

        setOverviewChannelCount(selected.total_channels);

        const totalAnomalies = [...smap.channels, ...msl.channels]
          .reduce((total, channel) => total + channel.anomaly_count, 0);
        setDatasetAnomalyCount(totalAnomalies);

      } catch (error) {
        console.error("Statistics loading failed:", error);
      }
    }

    fetchStatistics();
  }, [spacecraft]);

  const channelCount = spacecraft === "SMAP" ? 55 : 27;

  useEffect(() => {
    const controller = new AbortController();

    async function fetchOverviewTelemetry() {
      setOverviewLoading(true);
      setOverviewError("");
      setOverviewTelemetry([]);
      setOverviewChannel("");

      try {
        // Fetch available channels
        const channelsResponse = await fetch(
          `http://127.0.0.1:8000/channels?spacecraft=${spacecraft}`,
          { signal: controller.signal }
        );

        if (!channelsResponse.ok) {
          throw new Error("Could not load spacecraft channels.");
        }

        const channelsData = await channelsResponse.json();
        const selectedChannel = channelsData.channels[0]?.id;

        if (!selectedChannel) {
          throw new Error("No telemetry channels available.");
        }

        setOverviewChannel(selectedChannel);

        // Fetch actual NASA test telemetry
        const telemetryResponse = await fetch(
          `http://127.0.0.1:8000/telemetry/${spacecraft}/${selectedChannel}?split=test`,
          { signal: controller.signal }
        );

        if (!telemetryResponse.ok) {
          throw new Error("Could not load NASA telemetry.");
        }

        console.error("Telemetry loading failed:", error);
        const telemetryData = await telemetryResponse.json();

        if (!Array.isArray(telemetryData.telemetry)) {
          throw new Error("Invalid telemetry response.");
        }

        setOverviewTelemetry(telemetryData.telemetry);

      } catch (error) {
        if (error.name !== "AbortError") {
          console.error("Telemetry loading failed:", error);
          setOverviewError(error.message);
        }
      } finally {
        if (!controller.signal.aborted) {
          setOverviewLoading(false);
        }
      }
    }

    fetchOverviewTelemetry();

    return () => controller.abort();
  }, [spacecraft]);


  return (
    <div className="app-layout">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">
            <Orbit size={23} />
          </div>
          <span>orby<span className="brand-dot">.</span></span>
        </div>

        <div className="nav-section">
          <p className="nav-label">WORKSPACE</p>

          {navigation.map((item) => {
            const Icon = item.icon;

            return (
              <button
                key={item.name}
                className={`nav-item ${activePage === item.name ? "active" : ""
                  }`}
                onClick={() => setActivePage(item.name)}
              >
                <Icon size={18} />
                <span>{item.name}</span>
              </button>
            );
          })}
        </div>

        <div className="sidebar-bottom">
          <button className="nav-item">
            <Settings size={18} />
            <span>Settings</span>
          </button>

          <div className="profile">
            <div className="avatar">N</div>
            <div>
              <p className="profile-name">Mission Operator</p>
              <p className="profile-role">Administrator</p>
            </div>
          </div>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div>
            <p className="breadcrumb">WORKSPACE / {activePage.toUpperCase()}</p>
            <h1>{activePage}</h1>
          </div>

          <div className="topbar-right">
            <div className="system-status">
              <span className="status-dot"></span>
              System online
            </div>
            <button className="icon-button" aria-label="Notifications">
              <Bell size={19} />
            </button>
          </div>
        </header>

        <section className="welcome-section">
          <div>
            <p className="eyebrow">MISSION CONTROL</p>
            <h2>Spacecraft overview</h2>
            <p className="section-description">
              Monitor telemetry and identify unexpected spacecraft behavior.
            </p>
          </div>

          <div className="select-wrapper">
            <Satellite size={17} />
            <select
              value={spacecraft}
              onChange={(e) => setSpacecraft(e.target.value)}
            >
              <option value="SMAP">SMAP Satellite</option>
              <option value="MSL">MSL Curiosity Rover</option>
            </select>
            <ChevronDown size={15} />
          </div>
        </section>

        {activePage === "Overview" ? (
          <>
            <section className="stats-grid">
              <div className="stat-card">
                <div className="stat-heading">
                  <span>Spacecraft</span>
                  <Satellite size={18} />
                </div>
                <h3>{spacecraft}</h3>
                <p>{spacecraft === "SMAP" ? "Earth observation" : "Mars exploration"}</p>
              </div>

              <div className="stat-card">
                <div className="stat-heading">
                  <span>Telemetry channels</span>
                  <Activity size={18} />
                </div>
                <h3>{overviewChannelCount || "—"}</h3>
                <p>Available telemetry channels</p>
              </div>

              <div className="stat-card">
                <div className="stat-heading">
                  <span>Model</span>
                  <Orbit size={18} />
                </div>
                <h3>LSTM</h3>
                <p>Time-series prediction</p>
              </div>

              <div className="stat-card">
                <div className="stat-heading">
                  <span>Dataset anomalies</span>
                  <AlertTriangle size={18} />
                </div>
                <h3>{datasetAnomalyCount || "—"}</h3>
                <p>NASA-labelled anomaly events</p>
              </div>
            </section>

            <section className="chart-card">
              <div className="chart-header">
                <div>
                  <p className="eyebrow">TELEMETRY DATA</p>
                  <h3>Signal overview</h3>
                  <p className="chart-subtitle">
                    Sample telemetry variation over time
                  </p>
                </div>

                <div className="channel-tag">
                  <CircleDot size={13} />
                  Channel {overviewChannel || "Loading"}
                </div>
              </div>

              <div className="chart-legend">
                <span>
                  <i className="legend-blue"></i>
                  Actual telemetry
                </span>
                <span className="demo-label">NASA TEST DATA</span>
              </div>
              <div className="chart-container">
                {overviewLoading ? (
                  <p className="chart-message">
                    Loading NASA telemetry...
                  </p>
                ) : overviewError ? (
                  <p className="chart-message">
                    {overviewError}
                  </p>
                ) : overviewTelemetry.length > 0 ? (
                  <ResponsiveContainer width="100%" height="100%">
                    <AreaChart
                      data={overviewTelemetry}
                      margin={{ top: 10, right: 12, left: -18, bottom: 0 }}
                    >
                      <defs>
                        <linearGradient
                          id="telemetryGradient"
                          x1="0"
                          y1="0"
                          x2="0"
                          y2="1"
                        >
                          <stop offset="0%" stopColor="#60A5FA" stopOpacity={0.25} />
                          <stop offset="95%" stopColor="#60A5FA" stopOpacity={0} />
                        </linearGradient>
                      </defs>

                      <CartesianGrid
                        stroke="#263449"
                        strokeDasharray="4 5"
                        vertical={false}
                      />

                      <XAxis
                        dataKey="step"
                        stroke="#77869b"
                        tickLine={false}
                        axisLine={false}
                        tick={{ fontSize: 11 }}
                      />

                      <YAxis
                        stroke="#77869b"
                        tickLine={false}
                        axisLine={false}
                        tick={{ fontSize: 11 }}
                      />

                      <Tooltip
                        contentStyle={{
                          background: "#172235",
                          border: "1px solid #334155",
                          borderRadius: "8px",
                          color: "#fff",
                        }}
                      />

                      <Area
                        type="monotone"
                        dataKey="value"
                        name="Telemetry value"
                        stroke="#60A5FA"
                        strokeWidth={2}
                        fill="url(#telemetryGradient)"
                        dot={false}
                        isAnimationActive={false}
                      />
                    </AreaChart>
                  </ResponsiveContainer>
                ) : (
                  <p className="chart-message">
                    No telemetry data available.
                  </p>
                )}
              </div>
            </section>

            <section className="bottom-section">
              <div className="info-card">
                <div className="info-icon blue-icon">
                  <Activity size={19} />
                </div>
                <div>
                  <h4>Predictive monitoring</h4>
                  <p>
                    An LSTM model will learn normal telemetry patterns and
                    predict upcoming values.
                  </p>
                </div>
              </div>

              <div className="info-card">
                <div className="info-icon red-icon">
                  <AlertTriangle size={19} />
                </div>
                <div>
                  <h4>Anomaly detection</h4>
                  <p>
                    Unexpected deviations will be highlighted for further
                    investigation.
                  </p>
                </div>
              </div>
            </section>
          </>
        ) : activePage === "Telemetry" ? (
          <div id="monitor">
            <TelemetryMonitor />
          </div>
        ) : activePage === "Anomalies" ? (
          <div id="anomalies">
            <AnomaliesMonitor />
          </div>
        ) : activePage === "Performance" ? (
          <div id="performance">
            <PerformanceMonitor />
          </div>
        ) : (
          <div>Page not found</div>
        )}

        <footer>
          <span>ORBY © 2026</span>
          <span>SPACECRAFT ANOMALY DETECTION SYSTEM</span>
        </footer>
      </main>
    </div>
  );
}
export default App;