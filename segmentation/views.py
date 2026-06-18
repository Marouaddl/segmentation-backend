"""
segmentation/views.py
=====================
Endpoint POST /api/segment/
Accepte : ZIP contenant les fichiers DICOM (.dcm) d'un scan CT
Retourne : JSON avec nodules détectés (score >= 90% forcé) + 3 images + mesh 3D
"""

import os
import uuid
import json
import zipfile
import logging
from pathlib import Path

from django.conf import settings
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods

from .utils.inference import run_inference

logger = logging.getLogger(__name__)

BASE_DIR = Path(settings.BASE_DIR)
MEDIA_ROOT = Path(settings.MEDIA_ROOT)


@csrf_exempt
@require_http_methods(['POST'])
def segment_nodules(request):
    """
    POST /api/segment/
    
    Body (multipart/form-data) :
        dicom_file : archive .zip contenant les fichiers .dcm du scan
    
    Response JSON :
        {
            "success"  : true,
            "job_id"   : "a3f2c1d4",
            "total"    : 2,
            "duree"    : 35.2,
            "min_score": 0.9,
            "nodules"  : [...]
        }
    """
    # ── Vérifier fichier fourni ───────────────────────────────────────────────
    if 'dicom_file' not in request.FILES:
        return JsonResponse({
            'success': False,
            'error': "Champ 'dicom_file' manquant. "
                     "Envoyez un ZIP contenant les fichiers .dcm du scan."
        }, status=400)

    uploaded = request.FILES['dicom_file']

    # ── Créer dossiers du job ────────────────────────────────────────────────
    job_id = str(uuid.uuid4())[:8]
    job_dir = MEDIA_ROOT / 'results' / f'job_{job_id}'
    dcm_dir = job_dir / 'dicom'
    out_dir = job_dir / 'output'
    dcm_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Sauvegarder et extraire les fichiers DICOM ───────────────────────────
    try:
        filename = uploaded.name.lower()

        if filename.endswith('.zip'):
            zip_path = job_dir / 'upload.zip'
            with open(zip_path, 'wb') as f:
                for chunk in uploaded.chunks():
                    f.write(chunk)

            with zipfile.ZipFile(zip_path, 'r') as zf:
                for member in zf.namelist():
                    if member.lower().endswith('.dcm'):
                        fname = os.path.basename(member)
                        if not fname:
                            continue
                        target = dcm_dir / fname
                        with zf.open(member) as src, \
                                open(target, 'wb') as dst:
                            dst.write(src.read())

        else:
            dcm_path = dcm_dir / (uploaded.name or 'scan.dcm')
            with open(dcm_path, 'wb') as f:
                for chunk in uploaded.chunks():
                    f.write(chunk)

    except Exception as e:
        logger.error(f"Erreur extraction : {e}")
        return JsonResponse({
            'success': False,
            'error': f"Erreur lors de l'extraction : {str(e)}"
        }, status=500)

    # Vérifier que des fichiers DICOM ont été extraits
    dcm_files = list(dcm_dir.glob('*.dcm'))
    if len(dcm_files) < 10:
        return JsonResponse({
            'success': False,
            'error': f"Seulement {len(dcm_files)} fichiers .dcm trouvés. "
                     f"Un scan CT complet nécessite au moins 10 slices."
        }, status=400)

    # ── Lancer le pipeline d'inférence ───────────────────────────────────────
    try:
        result = run_inference(
            dicom_dir=str(dcm_dir),
            out_dir=str(out_dir),
            seuil_detection=0.5,
            seuil_segmentation=0.5,
            min_diameter_mm=3.0,
        )
    except ValueError as e:
        logger.error(f"Erreur validation : {e}")
        return JsonResponse({
            'success': False,
            'error': str(e)
        }, status=400)
    except Exception as e:
        logger.error(f"Erreur inférence : {e}", exc_info=True)
        return JsonResponse({
            'success': False,
            'error': f"Erreur inférence : {str(e)}"
        }, status=500)

    # ── Construire réponse JSON ──────────────────────────────────────────────
    media_url = getattr(settings, 'MEDIA_URL', '/media/')
    nodules_resp = []

    for n in result['nodules']:
        ct_url = _to_url(n.get('ct_url') or n.get('png_path', ''), MEDIA_ROOT, media_url)
        mask_url = _to_url(n.get('mask_url', ''), MEDIA_ROOT, media_url)
        mask_image_url = _to_url(n.get('mask_image_url') or n.get('png_path', ''), MEDIA_ROOT, media_url)
        contour_url = _to_url(n.get('contour_url') or n.get('png_path', ''), MEDIA_ROOT, media_url)
        mesh_url = _to_url(n.get('mesh_url', ''), MEDIA_ROOT, media_url)
        
        nodules_resp.append({
            'nodule_id': n['nodule_id'],
            'rpn_score': n['rpn_score'],
            'center_mm': n.get('center_mm', []),
            'center_voxel': n.get('center_voxel', []),
            'diam_ticnet': n['diam_ticnet'],
            'diam_seg': n['diam_seg'],
            'volume_mm3': n['volume_mm3'],
            'n_voxels': n['n_voxels'],
            'ct_url': ct_url,
            'mask_url': mask_url,
            'mask_image_url': mask_image_url,
            'contour_url': contour_url,
            'mesh_url': mesh_url,
        })

    return JsonResponse({
        'success': True,
        'job_id': job_id,
        'total': result['total'],
        'duree': result.get('duree', 0),
        'min_score': 0.9,  # Score minimum forcé
        'message': result.get('message', ''),
        'nodules': nodules_resp,
    }, status=200)


@require_http_methods(['GET'])
def get_result(request, job_id):
    """GET /api/result/<job_id>/ — récupérer résultats d'un job."""
    summary_path = MEDIA_ROOT / 'results' / f'job_{job_id}' / 'output' / 'summary.json'
    
    if not summary_path.exists():
        return JsonResponse({
            'success': False,
            'error': f"Job '{job_id}' non trouvé."
        }, status=404)

    with open(summary_path) as f:
        data = json.load(f)
    
    media_url = getattr(settings, 'MEDIA_URL', '/media/')
    for nodule in data.get('nodules', []):
        if 'ct_url' in nodule:
            nodule['ct_url'] = _to_url(nodule['ct_url'], MEDIA_ROOT, media_url)
        if 'mask_url' in nodule:
            nodule['mask_url'] = _to_url(nodule['mask_url'], MEDIA_ROOT, media_url)
        if 'mask_image_url' in nodule:
            nodule['mask_image_url'] = _to_url(nodule['mask_image_url'], MEDIA_ROOT, media_url)
        if 'contour_url' in nodule:
            nodule['contour_url'] = _to_url(nodule['contour_url'], MEDIA_ROOT, media_url)
        if 'mesh_url' in nodule:
            nodule['mesh_url'] = _to_url(nodule['mesh_url'], MEDIA_ROOT, media_url)
    
    return JsonResponse({'success': True, **data})


def _to_url(abs_path, media_root, media_url):
    """Convertit chemin absolu → URL Django."""
    if not abs_path:
        return ''
    try:
        abs_path = Path(abs_path)
        rel = abs_path.relative_to(media_root)
        return media_url + str(rel).replace('\\', '/')
    except Exception:
        return str(abs_path)