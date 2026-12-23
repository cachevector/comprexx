(function () {
  var root = document.documentElement;
  document.querySelector('.theme').addEventListener('click', function () {
    var next = root.dataset.theme === 'dark' ? 'light' : 'dark';
    var host = location.hostname;
    root.dataset.theme = next;
    // cv-theme is shared across every cachevector.org site.
    document.cookie = 'cv-theme=' + next + '; path=/; max-age=31536000; SameSite=Lax' +
      (/(^|\.)cachevector\.org$/.test(host) ? '; domain=.cachevector.org' : '');
  });

  function copy(button, text) {
    var label = button.innerHTML;
    navigator.clipboard.writeText(text).then(function () {
      button.textContent = 'Copied';
      setTimeout(function () { button.innerHTML = label; }, 1400);
    });
  }
  document.querySelectorAll('[data-copy]').forEach(function (b) {
    b.addEventListener('click', function () { if (b.textContent !== 'Copied') copy(b, b.dataset.copy); });
  });
  document.querySelectorAll('.code').forEach(function (box) {
    var b = document.createElement('button');
    b.className = 'copy'; b.type = 'button'; b.textContent = 'Copy';
    b.addEventListener('click', function () { if (b.textContent === 'Copy') copy(b, box.querySelector('pre').textContent.trim()); });
    box.appendChild(b);
  });

  var links = [].slice.call(document.querySelectorAll('.toc a'));
  var heads = links.map(function (a) { return document.getElementById(a.hash.slice(1)); });
  function mark() {
    var current = 0;
    heads.forEach(function (h, i) { if (h.getBoundingClientRect().top < 140) current = i; });
    if (innerHeight + scrollY >= document.body.scrollHeight - 4) current = heads.length - 1;
    links.forEach(function (a, i) { i === current ? a.setAttribute('aria-current', 'true') : a.removeAttribute('aria-current'); });
  }
  addEventListener('scroll', mark, { passive: true });
  mark();
})();
