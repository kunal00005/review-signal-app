import React, { useState } from "react";
import { createRoot } from "react-dom/client";
import {
  AudioLines,
  FlaskConical,
  ChartNoAxesCombined,
  Sun,
  Moon,
} from "lucide-react";
import Study from "./Study";
import Comparison from "./Comparison";
import binary from "../models/expanded/binary.json";
import three from "../models/expanded/three.json";
import "./style.css";

function Portfolio() {
  const [tab, show] = useState("Experiment"),
    [night, toggle] = useState(false);
  const experiment = tab === "Experiment";
  return (
    <>
      <header>
        <div className="wrap flex flex-wrap gap-3 items-center justify-between">
          <div className="brand">
            <span>
              <AudioLines size={23} />
            </span>
            Review Signal
          </div>
          <nav>
            {["Experiment", "Three classes", "Binary"].map((name, i) => (
              <button
                key={name}
                aria-pressed={name === tab}
                onClick={() => show(name)}
              >
                {i ? (
                  <ChartNoAxesCombined size={16} />
                ) : (
                  <FlaskConical size={16} />
                )}
                {name}
              </button>
            ))}
          </nav>
          <div className="flex items-center gap-2">
            <a
              href="https://kunal-reviews.onrender.com/"
              className="rounded-xl bg-violet-700 px-4 py-3 text-sm font-semibold"
              style={{ color: "white" }}
            >
              Try live predictions
            </a>
            <button
              aria-label="Toggle dark mode"
              onClick={() => {
                toggle(!night);
                document.documentElement.classList.toggle("dark", !night);
              }}
            >
              {night ? <Sun size={18} /> : <Moon size={18} />}
            </button>
          </div>
        </div>
      </header>
      <main className="wrap">
        <p className="eyebrow">Applied NLP · Product review classification</p>
        <h1 className="mb-5">
          {experiment ? "The neutral review experiment" : "Model comparison"}
        </h1>
        {experiment ? (
          <Study embedded={window.studyData} />
        ) : (
          <Comparison key={tab} info={tab === "Binary" ? binary : three} />
        )}
        <footer className="flex-wrap">
          Review Signal · Interactive evaluation report
          <a href="https://amazon-reviews-2023.github.io/">
            Amazon Reviews 2023 ↗
          </a>
          <a href="https://huggingface.co/nlptown/bert-base-multilingual-uncased-sentiment">
            BERT model card ↗
          </a>
        </footer>
      </main>
    </>
  );
}
createRoot(document.getElementById("root")).render(<Portfolio />);
