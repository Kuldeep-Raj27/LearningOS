/**
 * Learning OS — app.js (Phase 7)
 *
 * Responsibilities
 * ----------------
 * 1. Collect form inputs (two operand fractions + student answer)
 * 2. POST to /diagnose
 * 3. Render the result card (belief vector, misconception, policy, explanation)
 *
 * Design constraints
 * ------------------
 * - Vanilla JS only; no frameworks, no libraries.
 * - No hidden state; all UI state is derived from the last API response.
 * - Fails loudly: errors are displayed to the user, never silently swallowed.
 */

"use strict";

// Ensure a persistent unique tracking id exists inside localStorage
if (!localStorage.getItem("learning_os_session_id")) {
    let newId;
    try {
        newId = crypto.randomUUID();
    } catch (e) {
        newId = "session_" + Date.now() + "_" + Math.round(Math.random() * 1000000);
    }
    localStorage.setItem("learning_os_session_id", newId);
}
const CURRENT_SESSION_ID = localStorage.getItem("learning_os_session_id");

// ── DOM references ───────────────────────────────────────────────────────────
const form          = document.getElementById("diagnose-form");
const btnDiagnose   = document.getElementById("diagnose-btn");
const formError     = document.getElementById("form-error");
const resultSection = document.getElementById("result-section");

const inputANum  = document.getElementById("a-num");
const inputADen  = document.getElementById("a-den");
const inputBNum  = document.getElementById("b-num");
const inputBDen  = document.getElementById("b-den");
const inputAnsN  = document.getElementById("ans-num");
const inputAnsD  = document.getElementById("ans-den");

const resultIcon    = document.getElementById("result-icon");
const resultTitle   = document.getElementById("result-title");
const resultPolicy  = document.getElementById("result-policy");
const beliefList    = document.getElementById("belief-list");
const explanationSec = document.getElementById("explanation-section");
const explanationList = document.getElementById("explanation-list");
const policySection = document.getElementById("policy-section");
const policyMessage = document.getElementById("policy-message");

// ── Form submission ──────────────────────────────────────────────────────────
form.addEventListener("submit", async (e) => {
  e.preventDefault();
  formError.textContent = "";

  // Collect and validate
  const fields = [inputANum, inputADen, inputBNum, inputBDen, inputAnsN, inputAnsD];
  const values = fields.map((f) => parseInt(f.value, 10));

  if (values.some(isNaN)) {
    formError.textContent = "All six fields are required.";
    return;
  }

  const [aN, aD, bN, bD, ansN, ansD] = values;

  if (aD === 0 || bD === 0 || ansD === 0) {
    formError.textContent = "Denominators cannot be zero.";
    return;
  }

  // Loading state
  setLoading(true);
  resultSection.hidden = true;

  try {
    const response = await fetch("/diagnose", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        session_id: CURRENT_SESSION_ID, // Transmit state token
        a_numerator: aN, a_denominator: aD,
        b_numerator: bN, b_denominator: bD,
        student_numerator: ansN, student_denominator: ansD,
      }),
    });

    if (!response.ok) {
      const err = await response.json();
      const detail = Array.isArray(err.detail)
        ? err.detail.map((d) => d.msg).join("; ")
        : String(err.detail);
      throw new Error(detail);
    }

    const data = await response.json();
    renderResult(data);

  } catch (err) {
    formError.textContent = `Error: ${err.message}`;
  } finally {
    setLoading(false);
  }
});

// ── Render result card ───────────────────────────────────────────────────────
function renderResult(data) {
  const diagnosed = data.top_misconception !== null;

  // Icon + title
  resultIcon.textContent  = diagnosed ? "⚠️" : "✅";
  resultTitle.textContent = diagnosed
    ? "Misconception detected"
    : "No misconception detected";

  // Policy badge
  resultPolicy.textContent = data.policy;
  resultPolicy.className = "result-policy " + (diagnosed ? "policy-reminder" : "policy-ok");

  // Belief vector bars
  beliefList.innerHTML = "";
  for (const [misconId, score] of Object.entries(data.belief_vector)) {
    const pct = Math.round(score * 100);
    const item = document.createElement("div");
    item.className = "belief-item";
    item.innerHTML = `
      <div class="belief-label-row">
        <span class="belief-id">${misconId}</span>
        <span class="belief-pct">${pct}%</span>
      </div>
      <div class="belief-track">
        <div class="belief-fill" style="width:0%"></div>
      </div>`;
    beliefList.appendChild(item);
    // Animate after paint
    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        item.querySelector(".belief-fill").style.width = `${pct}%`;
      });
    });
  }

  // Explanation bullets
  if (data.explanation.length > 0) {
    explanationList.innerHTML = data.explanation
      .map((e) => `<li>${e}</li>`)
      .join("");
    explanationSec.hidden = false;
  } else {
    explanationSec.hidden = true;
  }

  // Policy message (hide if NO_ACTION and no misconception)
  if (diagnosed) {
    policyMessage.textContent = data.policy_message;
    policySection.hidden = false;
  } else {
    policySection.hidden = true;
  }

  resultSection.hidden = false;
}

// ── Loading state helper ─────────────────────────────────────────────────────
function setLoading(on) {
  btnDiagnose.disabled = on;
  btnDiagnose.classList.toggle("loading", on);
}
