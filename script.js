const menuToggle = document.querySelector('.menu-toggle');
const navLinks = document.querySelector('.nav-links');

if (menuToggle && navLinks) {
  menuToggle.addEventListener('click', () => navLinks.classList.toggle('open'));
}

async function loadSummaryTable() {
  const table = document.querySelector('#summary-table tbody');
  if (!table) return;

  try {
    const response = await fetch('outputs/summary_metrics.csv', { cache: 'no-store' });
    if (!response.ok) throw new Error('CSV non disponibile');

    const text = await response.text();
    const rows = text.trim().split('\n').map(row => row.split(','));
    const bodyRows = rows.slice(1);

    if (!bodyRows.length) return;

    table.innerHTML = bodyRows.map(cols => `
      <tr>${cols.map(col => `<td>${col.replaceAll('"', '')}</td>`).join('')}</tr>
    `).join('');
  } catch (error) {
    console.info('Summary metrics non ancora disponibili:', error.message);
  }
}

loadSummaryTable();
