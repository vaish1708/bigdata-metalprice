// static/script.js
const metalSelect = document.getElementById("metalSelect");
const plotImg = document.getElementById("plotImg");
const info = document.getElementById("info");
const checkBtn = document.getElementById("checkBtn");
const dateInput = document.getElementById("dateInput");
const result = document.getElementById("result");

metalSelect.addEventListener("change", () => {
  const metal = metalSelect.value;
  result.innerText = "";
  if (!metal) {
    info.innerText = "Select a metal to load graph";
    plotImg.src = "";
    return;
  }
  info.innerText = `Loading ${metal}...`;
  // server renders matplotlib PNG at /plot/<metal>.png
  plotImg.src = `/plot/${metal}.png?ts=${Date.now()}`;
  plotImg.onload = () => { info.innerText = `${metal} chart (last 5 years)`; };
  plotImg.onerror = () => { info.innerText = "Chart failed to load"; };
});

// Check price button
checkBtn.addEventListener("click", async () => {
  const metal = metalSelect.value;
  const date = dateInput.value;
  if (!metal) { alert("Please select a metal"); return; }
  if (!date) { alert("Please select a date"); return; }

  result.innerText = "Checking...";
  const res = await fetch("/get_price", {
    method: "POST",
    headers: {"Content-Type":"application/json"},
    body: JSON.stringify({metal, date})
  });
  const data = await res.json();
  if (data.status === "historical") {
    result.innerText = `Historical price on ${date}: $${data.price}`;
  } else if (data.status === "predicted") {
    result.innerText = `Predicted price on ${date}: $${Number(data.price).toFixed(4)}`;
  } else {
    result.innerText = `Status: ${data.status} | ${data.price}`;
  }
});
