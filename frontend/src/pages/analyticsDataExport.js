const fileDate = () => new Date().toISOString().slice(0, 10);

function downloadFile(content, filename, type) {
  const blob = new Blob([content], { type });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');

  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();

  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function csvCell(value) {
  const text = String(value ?? '');

  // Prevent spreadsheet formula execution when CSV is opened.
  const safe = /^[\s]*[=+\-@\t\r]/.test(text)
    ? "'" + text
    : text;

  return '"' + safe.replace(/"/g, '""') + '"';
}

export function exportAnalyticsCSV(data) {
  if (!data) throw new Error('Analytics data is unavailable.');

  const rows = [
    ['Section', 'Metric', 'Value'],
    ['Summary', 'Registered Users', data.total_users],
    ['Summary', 'Active Users', data.active_users],
    ['Summary', 'Platform Cases', data.total_cases],
    ['Summary', 'AI Predictions', data.total_predictions],
    ['Summary', 'Preprocessed Cases', data.preprocessed_cases],
    ['Summary', 'Pending Preprocessing', data.pending_preprocessing],
  ];

  const distributions = [
    ['User Roles', data.role_distribution],
    ['Clinical Review Status', data.clinical_status_distribution],
    ['AI Prediction Distribution', data.prediction_distribution],
  ];

  distributions.forEach(([section, values]) => {
    Object.entries(values || {}).forEach(([name, count]) => {
      rows.push([section, name, count]);
    });
  });

  (data.daily_trends || []).forEach(day => {
    rows.push(['Daily Registrations', day.date, day.registrations]);
    rows.push(['Daily Cases', day.date, day.cases]);
  });

  const csv = '\uFEFF' +
    rows.map(row => row.map(csvCell).join(',')).join('\r\n');

  downloadFile(
    csv,
    `DermAI_Analytics_${fileDate()}.csv`,
    'text/csv;charset=utf-8'
  );
}

export function exportAnalyticsJSON(data) {
  if (!data) throw new Error('Analytics data is unavailable.');

  const report = {
    report_name: 'DermAI Advanced Analytics',
    exported_at: new Date().toISOString(),
    disclaimer: 'Platform and research metrics only; not clinical validation.',
    analytics: data,
  };

  downloadFile(
    JSON.stringify(report, null, 2),
    `DermAI_Analytics_${fileDate()}.json`,
    'application/json;charset=utf-8'
  );
}
