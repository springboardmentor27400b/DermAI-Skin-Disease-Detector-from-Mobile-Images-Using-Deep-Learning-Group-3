import ExcelJS from 'exceljs';
import { jsPDF } from 'jspdf';
import { autoTable } from 'jspdf-autotable';

const sections = (data) => [
  {
    title: 'Summary',
    rows: [
      ['Registered Users', data.total_users ?? 0],
      ['Active Users', data.active_users ?? 0],
      ['Platform Cases', data.total_cases ?? 0],
      ['AI Predictions', data.total_predictions ?? 0],
      ['Preprocessed Cases', data.preprocessed_cases ?? 0],
      ['Pending Preprocessing', data.pending_preprocessing ?? 0],
    ],
  },
  {
    title: 'User Roles',
    rows: Object.entries(data.role_distribution || {}),
  },
  {
    title: 'Clinical Review Status',
    rows: Object.entries(data.clinical_status_distribution || {}),
  },
  {
    title: 'AI Prediction Distribution',
    rows: Object.entries(data.prediction_distribution || {}),
  },
  {
    title: 'Image Processing',
    rows: [
      ['Preprocessed', data.preprocessed_cases ?? 0],
      ['Pending', data.pending_preprocessing ?? 0],
    ],
  },
];

const reportDate = (data) =>
  data.generated_at
    ? `${data.generated_at} UTC`
    : new Date().toISOString();

const fileDate = () => new Date().toISOString().slice(0, 10);

function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export async function exportAnalyticsExcel(data) {
  if (!data) throw new Error('Analytics data is unavailable.');

  const workbook = new ExcelJS.Workbook();
  workbook.creator = 'DermAI Research Platform';
  workbook.created = new Date();

  for (const section of sections(data)) {
    const sheet = workbook.addWorksheet(section.title);
    sheet.columns = [
      { header: 'Metric / Category', key: 'metric', width: 34 },
      { header: 'Count', key: 'count', width: 18 },
    ];

    section.rows.forEach(([metric, count]) => {
      sheet.addRow([String(metric), Number(count) || 0]);
    });

    sheet.getRow(1).font = { bold: true, color: { argb: 'FFFFFFFF' } };
    sheet.getRow(1).fill = {
      type: 'pattern',
      pattern: 'solid',
      fgColor: { argb: 'FF263B72' },
    };
    sheet.getColumn(2).numFmt = '0';
    sheet.views = [{ state: 'frozen', ySplit: 1 }];
    sheet.autoFilter = { from: 'A1', to: `B${Math.max(2, sheet.rowCount)}` };
  }

  const trends = workbook.addWorksheet('Daily Trends');
  trends.columns = [
    { header: 'Date (UTC)', key: 'date', width: 20 },
    { header: 'Registrations', key: 'registrations', width: 20 },
    { header: 'Cases Created', key: 'cases', width: 20 },
  ];

  (data.daily_trends || []).forEach((day) => {
    trends.addRow([
      day.date || '',
      Number(day.registrations) || 0,
      Number(day.cases) || 0,
    ]);
  });

  trends.getRow(1).font = { bold: true, color: { argb: 'FFFFFFFF' } };
  trends.getRow(1).fill = {
    type: 'pattern',
    pattern: 'solid',
    fgColor: { argb: 'FF263B72' },
  };
  trends.views = [{ state: 'frozen', ySplit: 1 }];

  const info = workbook.addWorksheet('Report Info');
  info.addRow(['Report', 'DermAI Advanced Analytics']);
  info.addRow(['Generated At', reportDate(data)]);
  info.addRow(['Data Source', 'Admin Analytics API']);
  info.addRow([
    'Disclaimer',
    'Platform and research metrics only; not clinical validation.',
  ]);
  info.getColumn(1).width = 22;
  info.getColumn(2).width = 75;

  const buffer = await workbook.xlsx.writeBuffer();

  downloadBlob(
    new Blob([buffer], {
      type: 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
    }),
    `DermAI_Analytics_${fileDate()}.xlsx`
  );
}

export function exportAnalyticsPDF(data) {
  if (!data) throw new Error('Analytics data is unavailable.');

  const doc = new jsPDF();
  const pageWidth = doc.internal.pageSize.getWidth();
  const pageHeight = doc.internal.pageSize.getHeight();

  doc.setFontSize(19);
  doc.setTextColor(38, 59, 114);
  doc.text('DermAI Advanced Analytics', 14, 20);

  doc.setFontSize(10);
  doc.setTextColor(90, 90, 90);
  doc.text(`Generated: ${reportDate(data)}`, 14, 28);

  let y = 37;

  const drawTable = (title, rows, headers = ['Category', 'Count']) => {
    if (y > pageHeight - 45) {
      doc.addPage();
      y = 20;
    }

    doc.setFontSize(12);
    doc.setTextColor(38, 59, 114);
    doc.text(title, 14, y);

    autoTable(doc, {
      startY: y + 4,
      head: [headers],
      body: rows.length ? rows.map(row => row.map(String)) : [['No data', '0']],
      theme: 'grid',
      headStyles: { fillColor: [38, 59, 114] },
      styles: { fontSize: 9 },
      margin: { left: 14, right: 14 },
    });

    y = doc.lastAutoTable.finalY + 12;
  };

  sections(data).forEach((section) => {
    drawTable(section.title, section.rows);
  });

  drawTable(
    'Daily Trends (Last 30 UTC Days)',
    (data.daily_trends || []).map((day) => [
      day.date || '',
      day.registrations ?? 0,
      day.cases ?? 0,
    ]),
    ['Date', 'Registrations', 'Cases']
  );

  const pages = doc.internal.getNumberOfPages();

  for (let page = 1; page <= pages; page++) {
    doc.setPage(page);
    doc.setFontSize(8);
    doc.setTextColor(110, 110, 110);
    doc.text(
      'Research metrics only - not clinical validation.',
      14,
      pageHeight - 10
    );
    doc.text(
      `Page ${page} of ${pages}`,
      pageWidth - 14,
      pageHeight - 10,
      { align: 'right' }
    );
  }

  doc.save(`DermAI_Analytics_${fileDate()}.pdf`);
}
