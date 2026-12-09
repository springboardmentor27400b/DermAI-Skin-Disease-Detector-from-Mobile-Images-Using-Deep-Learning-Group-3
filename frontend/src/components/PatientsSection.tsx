import React, { useState, useEffect } from 'react';
import {
  Users,
  Search,
  Plus,
  FolderHeart,
  ChevronRight,
  UserCheck,
  Calendar,
  Eye,
  X,
  FileText,
} from 'lucide-react';
import {
  Patient,
  fetchPatients,
  createPatient,
  fetchPatientDetail,
} from '../api';

interface PatientsSectionProps {
  onSelectCase: (caseId: string) => void;
}

export const PatientsSection: React.FC<PatientsSectionProps> = ({ onSelectCase }) => {
  const [patients, setPatients] = useState<Patient[]>([]);
  const [loading, setLoading] = useState<boolean>(true);
  const [search, setSearch] = useState<string>('');
  const [selectedPatient, setSelectedPatient] = useState<Patient | null>(null);
  const [isCreateOpen, setIsCreateOpen] = useState<boolean>(false);

  // New patient form fields
  const [newName, setNewName] = useState<string>('');
  const [newAge, setNewAge] = useState<string>('');
  const [newSex, setNewSex] = useState<string>('female');
  const [newBloodGroup, setNewBloodGroup] = useState<string>('');
  const [newNotes, setNewNotes] = useState<string>('');

  const loadPatients = async (query?: string) => {
    setLoading(true);
    try {
      const data = await fetchPatients(query);
      setPatients(data);
    } catch (err) {
      console.error('Error fetching patients:', err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadPatients();
  }, []);

  const handleSearch = (e: React.FormEvent) => {
    e.preventDefault();
    loadPatients(search);
  };

  const handleCreateSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newName.trim()) return;

    try {
      await createPatient({
        full_name: newName.trim(),
        age: newAge ? Number(newAge) : undefined,
        sex: newSex || undefined,
        blood_group: newBloodGroup.trim() || undefined,
        notes: newNotes.trim(),
      });
      setIsCreateOpen(false);
      setNewName('');
      loadPatients();
    } catch (err: any) {
      alert(`Error creating patient: ${err.message}`);
    }
  };

  const openPatientDetail = async (patId: string) => {
    try {
      const detail = await fetchPatientDetail(patId);
      setSelectedPatient(detail);
    } catch (err: any) {
      alert(`Error loading patient dossier: ${err.message}`);
    }
  };

  return (
    <div style={{ padding: '1.75rem', maxWidth: '1440px', margin: '0 auto', width: '100%' }}>
      {/* Header */}
      <div
        className="card"
        style={{
          padding: '1.5rem',
          marginBottom: '1.5rem',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          flexWrap: 'wrap',
          gap: '1rem',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: '14px' }}>
          <div
            style={{
              width: '46px',
              height: '46px',
              borderRadius: '12px',
              background: 'rgba(59, 130, 246, 0.12)',
              color: '#3b82f6',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
            }}
          >
            <Users size={26} />
          </div>
          <div>
            <h2 style={{ fontSize: '1.3rem', fontWeight: 800 }}>Patient Management & Registry</h2>
            <p style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}>
              De-identified patient cohorts, demographic tracking, and clinical case linkages stored in MongoDB.
            </p>
          </div>
        </div>

        <button onClick={() => setIsCreateOpen(true)} className="btn-primary" style={{ padding: '8px 16px', fontSize: '0.85rem' }}>
          <Plus size={16} /> Register New Patient
        </button>
      </div>

      {/* Search Bar */}
      <div className="card" style={{ padding: '1rem', marginBottom: '1.5rem' }}>
        <form onSubmit={handleSearch} style={{ display: 'flex', gap: '10px' }}>
          <div style={{ position: 'relative', flex: 1 }}>
            <Search size={16} style={{ position: 'absolute', left: '12px', top: '12px', color: 'var(--text-muted)' }} />
            <input
              type="text"
              placeholder="Search by Patient ID (e.g. PAT-2026-0001), patient name, or clinical notes..."
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              style={{
                width: '100%',
                padding: '10px 14px 10px 38px',
                borderRadius: '8px',
                border: '1px solid var(--border-subtle)',
                background: 'var(--bg-surface-subtle)',
                color: 'var(--text-primary)',
                fontSize: '0.88rem',
              }}
            />
          </div>
          <button type="submit" className="btn-secondary">
            Search
          </button>
        </form>
      </div>

      {/* Patient Table */}
      <div className="card" style={{ padding: '1.25rem' }}>
        <div style={{ overflowX: 'auto' }}>
          {loading ? (
            <div style={{ padding: '2rem', textAlign: 'center', color: 'var(--text-muted)' }}>
              Loading patient registry from MongoDB...
            </div>
          ) : patients.length === 0 ? (
            <div style={{ padding: '2rem', textAlign: 'center', color: 'var(--text-muted)' }}>
              No patient profiles found. Click "Register New Patient" to create a demonstration record.
            </div>
          ) : (
            <table className="table-custom">
              <thead>
                <tr>
                  <th>Patient ID</th>
                  <th>Full Name</th>
                  <th>Age / Sex</th>
                  <th>Blood Group</th>
                  <th>Clinical Notes</th>
                  <th>Registered Date</th>
                  <th style={{ textAlign: 'right' }}>Actions</th>
                </tr>
              </thead>
              <tbody>
                {patients.map((pat) => (
                  <tr key={pat.patient_id}>
                    <td>
                      <code style={{ fontWeight: 700, color: 'var(--accent-primary)' }}>{pat.patient_id}</code>
                    </td>
                    <td>
                      <strong>{pat.full_name}</strong>
                    </td>
                    <td>
                      {pat.age ?? 'N/A'} yrs / <span style={{ textTransform: 'capitalize' }}>{pat.sex || 'unknown'}</span>
                    </td>
                    <td>
                      <span className="badge badge-info" style={{ fontSize: '0.72rem' }}>
                        {pat.blood_group || 'Unspecified'}
                      </span>
                    </td>
                    <td style={{ maxWidth: '280px', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                      {pat.notes || pat.medical_history || 'No clinical notes recorded.'}
                    </td>
                    <td>{new Date(pat.created_at).toLocaleDateString()}</td>
                    <td style={{ textAlign: 'right' }}>
                      <button
                        onClick={() => openPatientDetail(pat.patient_id)}
                        className="btn-secondary"
                        style={{ padding: '5px 10px', fontSize: '0.75rem' }}
                      >
                        <Eye size={13} /> View Dossier
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </div>

      {/* Patient Dossier Modal */}
      {selectedPatient && (
        <div
          style={{
            position: 'fixed',
            top: 0,
            left: 0,
            right: 0,
            bottom: 0,
            backgroundColor: 'rgba(0,0,0,0.6)',
            backdropFilter: 'blur(4px)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            zIndex: 100,
            padding: '1rem',
          }}
        >
          <div
            className="card"
            style={{
              maxWidth: '700px',
              width: '100%',
              maxHeight: '85vh',
              display: 'flex',
              flexDirection: 'column',
              padding: '1.5rem',
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '1rem' }}>
              <div>
                <h3 style={{ fontSize: '1.2rem', fontWeight: 800 }}>{selectedPatient.full_name}</h3>
                <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                  ID: <code style={{ color: 'var(--accent-primary)', fontWeight: 700 }}>{selectedPatient.patient_id}</code>
                </span>
              </div>
              <button onClick={() => setSelectedPatient(null)} className="btn-secondary" style={{ padding: '6px', borderRadius: '50%' }}>
                <X size={16} />
              </button>
            </div>

            <div style={{ flex: 1, overflowY: 'auto', display: 'flex', flexDirection: 'column', gap: '1rem' }}>
              {/* Demographics Summary */}
              <div style={{ background: 'var(--bg-surface-subtle)', padding: '12px', borderRadius: '10px' }}>
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: '10px', fontSize: '0.82rem' }}>
                  <div>
                    <span style={{ color: 'var(--text-muted)' }}>Age: </span>
                    <strong>{selectedPatient.age ?? 'N/A'} years</strong>
                  </div>
                  <div>
                    <span style={{ color: 'var(--text-muted)' }}>Sex: </span>
                    <strong style={{ textTransform: 'capitalize' }}>{selectedPatient.sex || 'Unknown'}</strong>
                  </div>
                  <div>
                    <span style={{ color: 'var(--text-muted)' }}>Blood Group: </span>
                    <strong>{selectedPatient.blood_group || 'Unspecified'}</strong>
                  </div>
                </div>
              </div>

              {/* Linked Cases */}
              <div>
                <h4 style={{ fontSize: '0.95rem', fontWeight: 700, marginBottom: '8px' }}>
                  Linked Clinical Screening Cases ({selectedPatient.cases?.length || 0})
                </h4>
                {selectedPatient.cases && selectedPatient.cases.length > 0 ? (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
                    {selectedPatient.cases.map((c) => (
                      <div
                        key={c.case_id}
                        style={{
                          padding: '10px 14px',
                          borderRadius: '8px',
                          background: 'var(--bg-surface-elevated)',
                          border: '1px solid var(--border-subtle)',
                          display: 'flex',
                          alignItems: 'center',
                          justifyContent: 'space-between',
                        }}
                      >
                        <div>
                          <strong>{c.case_id}</strong> — <span style={{ color: 'var(--text-muted)' }}>{c.anatomical_site || 'Unspecified'}</span>
                        </div>
                        <button
                          onClick={() => {
                            setSelectedPatient(null);
                            onSelectCase(c.case_id);
                          }}
                          className="btn-primary"
                          style={{ padding: '4px 10px', fontSize: '0.75rem' }}
                        >
                          Open Analysis <ChevronRight size={14} />
                        </button>
                      </div>
                    ))}
                  </div>
                ) : (
                  <div style={{ fontSize: '0.82rem', color: 'var(--text-muted)' }}>No cases yet for this patient.</div>
                )}
              </div>
            </div>

            <div style={{ marginTop: '1rem', display: 'flex', justifyContent: 'flex-end' }}>
              <button onClick={() => setSelectedPatient(null)} className="btn-secondary">
                Close Dossier
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Register Patient Modal */}
      {isCreateOpen && (
        <div
          style={{
            position: 'fixed',
            top: 0,
            left: 0,
            right: 0,
            bottom: 0,
            backgroundColor: 'rgba(0,0,0,0.6)',
            backdropFilter: 'blur(4px)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            zIndex: 100,
            padding: '1rem',
          }}
        >
          <form
            onSubmit={handleCreateSubmit}
            className="card"
            style={{ maxWidth: '520px', width: '100%', padding: '1.5rem' }}
          >
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '1rem' }}>
              <h3 style={{ fontSize: '1.15rem', fontWeight: 800 }}>Create Patient Profile</h3>
              <button type="button" onClick={() => setIsCreateOpen(false)} className="btn-secondary" style={{ padding: '6px', borderRadius: '50%' }}>
                <X size={16} />
              </button>
            </div>

            <div style={{ display: 'flex', flexDirection: 'column', gap: '12px', marginBottom: '1.5rem' }}>
              <div>
                <label style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--text-secondary)' }}>Full Name</label>
                <input
                  type="text"
                  required
                  placeholder="Enter patient full name"
                  value={newName}
                  onChange={(e) => setNewName(e.target.value)}
                  style={{
                    width: '100%',
                    padding: '8px 12px',
                    borderRadius: '8px',
                    border: '1px solid var(--border-subtle)',
                    background: 'var(--bg-surface-subtle)',
                    color: 'var(--text-primary)',
                    marginTop: '4px',
                  }}
                />
              </div>

              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '10px' }}>
                <div>
                  <label style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--text-secondary)' }}>Age</label>
                  <input
                    type="number"
                    value={newAge}
                    onChange={(e) => setNewAge(e.target.value)}
                    style={{
                      width: '100%',
                      padding: '8px 12px',
                      borderRadius: '8px',
                      border: '1px solid var(--border-subtle)',
                      background: 'var(--bg-surface-subtle)',
                      color: 'var(--text-primary)',
                      marginTop: '4px',
                    }}
                  />
                </div>
                <div>
                  <label style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--text-secondary)' }}>Sex</label>
                  <select
                    value={newSex}
                    onChange={(e) => setNewSex(e.target.value)}
                    style={{
                      width: '100%',
                      padding: '8px 12px',
                      borderRadius: '8px',
                      border: '1px solid var(--border-subtle)',
                      background: 'var(--bg-surface-subtle)',
                      color: 'var(--text-primary)',
                      marginTop: '4px',
                    }}
                  >
                    <option value="female">Female</option>
                    <option value="male">Male</option>
                    <option value="other">Other / Non-binary</option>
                  </select>
                </div>
              </div>

              <div>
                <label style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--text-secondary)' }}>Clinical Notes</label>
                <textarea
                  rows={3}
                  placeholder="Clinical observations or anatomical areas of interest..."
                  value={newNotes}
                  onChange={(e) => setNewNotes(e.target.value)}
                  style={{
                    width: '100%',
                    padding: '8px 12px',
                    borderRadius: '8px',
                    border: '1px solid var(--border-subtle)',
                    background: 'var(--bg-surface-subtle)',
                    color: 'var(--text-primary)',
                    marginTop: '4px',
                  }}
                />
              </div>
            </div>

            <div style={{ display: 'flex', justifyContent: 'flex-end', gap: '10px' }}>
              <button type="button" onClick={() => setIsCreateOpen(false)} className="btn-secondary">
                Cancel
              </button>
              <button type="submit" className="btn-primary">
                Save to MongoDB
              </button>
            </div>
          </form>
        </div>
      )}
    </div>
  );
};

