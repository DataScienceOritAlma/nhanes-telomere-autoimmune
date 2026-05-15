/* NHANES Telomere–Autoimmune — landing page interactions.
   Vanilla JS, no dependencies. Three behaviours:
   1. scroll-reveal sections   2. animated stat counters
   3. Model-A age-ablation toggle + back-to-top button. */
(function () {
  "use strict";

  var reduce = window.matchMedia &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  /* ---- 1. scroll reveal ------------------------------------------ */
  var reveals = document.querySelectorAll(".reveal");
  if (reduce || !("IntersectionObserver" in window)) {
    reveals.forEach(function (el) { el.classList.add("in"); });
  } else {
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); }
      });
    }, { threshold: 0.12 });
    reveals.forEach(function (el) { io.observe(el); });
  }

  /* ---- 2. animated counters ------------------------------------- */
  function animateNum(el) {
    var to = parseFloat(el.dataset.to);
    var dec = parseInt(el.dataset.dec || "0", 10);
    if (reduce) { el.textContent = to.toFixed(dec); return; }
    var start = performance.now(), dur = 1100;
    function frame(now) {
      var t = Math.min((now - start) / dur, 1);
      var eased = 1 - Math.pow(1 - t, 3);          // easeOutCubic
      var val = to * eased;
      el.textContent = (dec ? val.toFixed(dec) : Math.round(val).toLocaleString("en-US"));
      if (t < 1) requestAnimationFrame(frame);
      else el.textContent = dec ? to.toFixed(dec) : to.toLocaleString("en-US");
    }
    requestAnimationFrame(frame);
  }
  var nums = document.querySelectorAll(".stat .num");
  if (!("IntersectionObserver" in window)) {
    nums.forEach(animateNum);
  } else {
    var io2 = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (e.isIntersecting) { animateNum(e.target); io2.unobserve(e.target); }
      });
    }, { threshold: 0.6 });
    nums.forEach(function (el) { io2.observe(el); });
  }

  /* ---- 3a. Model-A ablation toggle ------------------------------ */
  var fill = document.getElementById("ablFill");
  var val = document.getElementById("ablVal");
  var btns = document.querySelectorAll(".abl-btns button");
  btns.forEach(function (b) {
    b.addEventListener("click", function () {
      btns.forEach(function (x) { x.classList.remove("on"); });
      b.classList.add("on");
      fill.style.width = b.dataset.w + "%";
      val.textContent = "R² = " + parseFloat(b.dataset.r).toFixed(3);
    });
  });

  /* ---- 3b. back-to-top ------------------------------------------ */
  var toTop = document.getElementById("toTop");
  if (toTop) {
    window.addEventListener("scroll", function () {
      toTop.classList.toggle("show", window.scrollY > 600);
    }, { passive: true });
  }
})();
