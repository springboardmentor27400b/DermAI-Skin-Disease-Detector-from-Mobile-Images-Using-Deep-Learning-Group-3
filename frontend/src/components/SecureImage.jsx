import { useEffect, useState } from 'react';
import { getStoredToken } from '../api';

export default function SecureImage({
    src,
    alt = 'DermAI case image',
    style,
    className,
    ...props
}) {
    const [imageUrl, setImageUrl] = useState('');
    const [loading, setLoading] = useState(true);
    const [error, setError] = useState('');

    const token = getStoredToken();

    useEffect(() => {
        const controller = new AbortController();
        let objectUrl = '';
        let active = true;

        setImageUrl('');
        setError('');
        setLoading(true);

        async function loadImage() {
            try {
                if (!src || !token) {
                    throw new Error('Image unavailable');
                }

                const apiBase =
                    import.meta.env.VITE_API_URL ||
                    'http://127.0.0.1:8000';

                const base = new URL(
                    apiBase.replace(/\/$/, '') + '/',
                    window.location.origin
                );

                const target = new URL(src, window.location.origin);

                if (
                    target.origin !== base.origin ||
                    (
                        !target.pathname.startsWith(base.pathname + 'uploads/') &&
                        !target.pathname.startsWith(base.pathname + 'ml/artifacts/')
                    )
                ) {
                    throw new Error('Invalid image source');
                }

                const response = await fetch(target.href, {
                    headers: {
                        Authorization: `Bearer ${token}`,
                    },
                    signal: controller.signal,
                    cache: 'no-store',
                    redirect: 'error',
                });

                if (!response.ok) {
                    throw new Error(
                        `Image unavailable (${response.status})`
                    );
                }

                const blob = await response.blob();

                if (!blob.type.startsWith('image/')) {
                    throw new Error('Invalid image response');
                }

                if (!active) return;

                objectUrl = URL.createObjectURL(blob);
                setImageUrl(objectUrl);
            } catch (err) {
                if (active && err.name !== 'AbortError') {
                    setError(err.message);
                }
            } finally {
                if (active) {
                    setLoading(false);
                }
            }
        }

        loadImage();

        return () => {
            active = false;
            controller.abort();

            if (objectUrl) {
                URL.revokeObjectURL(objectUrl);
            }
        };
    }, [src, token]);

    if (loading || error) {
        return (
            <div
                className={className}
                style={{
                    ...style,
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    background: '#f1f5f9',
                    color: '#64748b',
                    fontSize: '12px',
                    minHeight: '40px',
                }}
            >
                {loading ? 'Loading image...' : error}
            </div>
        );
    }

    return (
        <img
            {...props}
            src={imageUrl}
            alt={alt}
            style={style}
            className={className}
        />
    );
}