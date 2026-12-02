import { useEffect, useState } from 'react';
import { padufesApi } from '../api';

function DatasetImage({ imageId }) {
  const [url, setUrl] = useState('');

  useEffect(() => {
    let active = true;
    let objectUrl = '';

    setUrl('');

    padufesApi.getImage(imageId)
      .then((blob) => {
        objectUrl = URL.createObjectURL(blob);
        if (active) setUrl(objectUrl);
        else URL.revokeObjectURL(objectUrl);
      })
      .catch(() => {});

    return () => {
      active = false;
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [imageId]);

  return url ? (
    <img
      src={url}
      alt="PAD-UFES-20 skin lesion"
      loading="lazy"
      style={{
        width: '100%',
        height: 170,
        objectFit: 'cover',
        borderRadius: 8
      }}
    />
  ) : (
    <div style={{
      height: 170,
      display: 'grid',
      placeItems: 'center',
      background: '#e5e7eb',
      borderRadius: 8
    }}>
      Loading image...
    </div>
  );
}

export default function PadufesExplorer() {
  const [split, setSplit] = useState('all');
  const [diagnostic, setDiagnostic] = useState('all');
  const [page, setPage] = useState(1);
  const [data, setData] = useState(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    let active = true;

    setLoading(true);
    setError('');
    setData(null);

    padufesApi.listImages({ split, diagnostic, page })
      .then((result) => {
        if (active) setData(result);
      })
      .catch((err) => {
        if (active) setError(err.message);
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    return () => {
      active = false;
    };
  }, [split, diagnostic, page]);

  const totalPages = Math.max(
    1,
    Math.ceil((data?.total || 0) / 24)
  );

  return (
    <section style={{ marginTop: 24 }}>
      <h2>PAD-UFES-20 Image Explorer</h2>
      <p>
        Browse locally available research images by diagnostic
        class and training split.
      </p>

      <div style={{
        display: 'flex',
        gap: 12,
        flexWrap: 'wrap',
        marginBottom: 20
      }}>
        <label>
          Dataset split{' '}
          <select
            value={split}
            onChange={(e) => {
              setSplit(e.target.value);
              setPage(1);
            }}
          >
            <option value="all">All splits</option>
            <option value="train">Training</option>
            <option value="val">Validation</option>
            <option value="test">Testing</option>
          </select>
        </label>

        <label>
          Disease class{' '}
          <select
            value={diagnostic}
            onChange={(e) => {
              setDiagnostic(e.target.value);
              setPage(1);
            }}
          >
            <option value="all">All classes</option>
            {['ACK', 'BCC', 'MEL', 'NEV', 'SCC', 'SEK'].map(
              (label) => (
                <option key={label} value={label}>
                  {label}
                </option>
              )
            )}
          </select>
        </label>
      </div>

      {loading && <p>Loading dataset records...</p>}

      {error && (
        <p role="alert" style={{ color: '#dc2626' }}>
          {error}
        </p>
      )}

      {data && (
        <>
          <p>
            <strong>{data.total}</strong> matching images
            {' '}? Page {page} of {totalPages}
          </p>

          <div style={{
            display: 'grid',
            gridTemplateColumns:
              'repeat(auto-fill, minmax(190px, 1fr))',
            gap: 16
          }}>
            {data.items.map((item) => (
              <article
                key={item.image_id}
                style={{
                  padding: 12,
                  border: '1px solid #d1d5db',
                  borderRadius: 12,
                  background: 'var(--color-surface, white)'
                }}
              >
                <DatasetImage imageId={item.image_id} />
                <p style={{
                  fontSize: 12,
                  overflowWrap: 'anywhere'
                }}>
                  {item.image_id}
                </p>
                <strong>{item.diagnostic}</strong>
                <p style={{ fontSize: 12 }}>
                  Split: {item.split}
                </p>
              </article>
            ))}
          </div>

          <div style={{
            display: 'flex',
            gap: 12,
            alignItems: 'center',
            justifyContent: 'center',
            marginTop: 24
          }}>
            <button
              type="button"
              disabled={page <= 1 || loading}
              onClick={() => setPage((p) => p - 1)}
            >
              Previous
            </button>

            <span>Page {page} / {totalPages}</span>

            <button
              type="button"
              disabled={page >= totalPages || loading}
              onClick={() => setPage((p) => p + 1)}
            >
              Next
            </button>
          </div>
        </>
      )}
    </section>
  );
}
