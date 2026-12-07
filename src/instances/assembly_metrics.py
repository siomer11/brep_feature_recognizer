"""Report engineering assembly errors against CAD-construction evidence."""
from collections import Counter, defaultdict

from src.holes.crosswalk import HOLE_PARENT_IDS


def assembly_challenge_metrics(per_part, labels_by_part):
    """Count verified negative holes and fastener faces independently of predictions."""
    totals = defaultdict(Counter)
    for part in per_part:
        label = labels_by_part[part['part_id']]
        evidence = label['assembly_benchmark']
        counts = Counter(parts=1, negative_holes=0, negative_holes_with_thread_false_positive=0,
                         clearance_holes=0, clearance_holes_with_thread_false_positive=0,
                         internal_thread_holes=0, internal_thread_holes_detected=0)
        truth = [row for row in part['ground_truth'] if row['class_id'] in HOLE_PARENT_IDS]
        predicted = [row for row in part['predictions'] if row['class_id'] in HOLE_PARENT_IDS]
        thread_truth = {frozenset(row['face_ids']): row['status'] for row in label['thread_truth']
                        if row.get('scope') != 'solid'}
        thread = {i for i, row in enumerate(predicted)
                  if part.get('hole_subtype_predictions', {}).get(str(row['instance_id']), {}).get('subtype_id') == 10}
        matched = {pair['gt_index']: pair['pred_index'] for pair in part['holes']['thresholds']['0.5']['matches']}
        for i, instance in enumerate(truth):
            status = thread_truth.get(frozenset(instance['face_ids']))
            if status == 'modeled_internal_thread':
                counts['internal_thread_holes'] += 1
                counts['internal_thread_holes_detected'] += matched.get(i) in thread
            elif status in ('smooth_hole', 'coaxial_fastener_clearance'):
                counts['negative_holes'] += 1
                counts['negative_holes_with_thread_false_positive'] += matched.get(i) in thread
                if status == 'coaxial_fastener_clearance':
                    counts['clearance_holes'] += 1
                    counts['clearance_holes_with_thread_false_positive'] += matched.get(i) in thread
        fastener_faces = set(evidence['verified_external_fastener_face_ids'])
        predicted_faces = {face for row in predicted for face in row['face_ids']}
        counts['verified_fastener_faces'] = len(fastener_faces)
        counts['fastener_faces_predicted_as_hole'] = len(fastener_faces & predicted_faces)
        counts['fastener_parts_with_hole_false_positive'] += bool(fastener_faces & predicted_faces)
        counts['parts_with_verified_fastener_faces'] += bool(fastener_faces)
        if 'feature_truth' in evidence:
            exterior = set(evidence['verified_exterior_face_ids'])
            all_predicted_faces = {face for row in part['predictions'] for face in row['face_ids']}
            main_bores = {frozenset(item['face_ids']) for item in evidence['feature_truth']
                          if item['role'] == 'main_bore'}
            counts['verified_exterior_faces'] = len(exterior)
            counts['exterior_faces_predicted_as_feature'] = len(exterior & all_predicted_faces)
            counts['exterior_faces_predicted_as_hole'] = len(exterior & predicted_faces)
            counts['main_bores'] = len(main_bores)
            counts['main_bores_matched'] = sum(frozenset(truth[i]['face_ids']) in main_bores for i in matched)
        for result in (totals['all'], totals[evidence['scenario']]):
            result.update(counts)
    return {name: {**counts,
                  'negative_hole_thread_fp_rate': (counts['negative_holes_with_thread_false_positive'] / counts['negative_holes']
                                                     if counts['negative_holes'] else None),
                  'fastener_face_hole_fp_rate': (counts['fastener_faces_predicted_as_hole'] / counts['verified_fastener_faces']
                                                 if counts['verified_fastener_faces'] else None),
                  **({'exterior_feature_fp_rate': counts['exterior_faces_predicted_as_feature'] / counts['verified_exterior_faces'],
                      'exterior_hole_fp_rate': counts['exterior_faces_predicted_as_hole'] / counts['verified_exterior_faces']}
                     if counts['verified_exterior_faces'] else {}),
                  **({'main_bore_recall_50': counts['main_bores_matched'] / counts['main_bores']}
                     if counts['main_bores'] else {})}
            for name, counts in totals.items()}
