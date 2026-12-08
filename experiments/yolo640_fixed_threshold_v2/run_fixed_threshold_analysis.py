"""Evaluate three detectors at fixed threshold using the original error-analysis matcher."""
from pathlib import Path
from collections import Counter
import csv, hashlib, importlib.util, json, math, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
GT_PATH = ROOT/'datasets/vn_signs_split_v2_reviewed/annotations/val.json'
PREDS = {'yolo640':ROOT/'experiments/compare_yolo_640_1280_val/yolo640_predictions.json', 'yolo1280':ROOT/'experiments/compare_yolo_640_1280_val/yolo1280_predictions.json', 'fasterrcnn':ROOT/'experiments/compare_yolo_frcnn_val/fasterrcnn_predictions.json'}
ORIGINAL = ROOT/'experiments/error_analysis_v2/run_error_analysis.py'
OLD_SUMMARY = ROOT/'experiments/error_analysis_v2/summary.json'
OLD_ROWS = ROOT/'experiments/error_analysis_v2/error_review.csv'
OLD_SMALL = ROOT/'experiments/error_analysis_v2/small_sign_comparison.csv'
AP_SUMMARY = ROOT/'experiments/per_class_analysis_v2/summary.json'
OLD_AP = ROOT/'ket_qua_v2/yolo640_val_metrics.json'

def read(path):
    if not path.is_file(): raise FileNotFoundError(f'Thieu file bat buoc: {path}')
    return json.loads(path.read_text(encoding='utf-8-sig'))
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for x in iter(lambda:f.read(1024*1024),b''): h.update(x)
    return h.hexdigest()
def ratio(a,b): return a/b if b else None
def metrics(tp,fp,fn):
    return {'precision':ratio(tp,tp+fp),'recall':ratio(tp,tp+fn),'f1':ratio(2*tp,2*tp+fp+fn),'miss_rate':ratio(fn,tp+fn)}
def csv_write(name,rows,fields=None):
    if fields is None: fields=list(rows[0].keys())
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
def jwrite(name,obj): (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def table_rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def main():
    # No original output side effects: import only, never call original.main().
    sys.dont_write_bytecode=True
    spec=importlib.util.spec_from_file_location('original_error_analysis',ORIGINAL)
    original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
    if (original.CONF,original.IOU,original.LOC_MIN)!=(.25,.5,.1):raise ValueError('Original thresholds differ from task')
    gt=read(GT_PATH); preds={k:read(v) for k,v in PREDS.items()}; old=read(OLD_SUMMARY); aps=read(AP_SUMMARY); original.validate(gt,preds)
    assert len(gt['images'])==441 and len(gt['annotations'])==1017 and len(gt['categories'])==7
    ids={im['id'] for im in gt['images']}; cats={c['id']:c['name'] for c in gt['categories']}; assert sorted(cats)==list(range(1,8))
    small=[a for a in gt['annotations'] if a['bbox'][2]*a['bbox'][3]<1024];assert len(small)==826
    hashes={'ground_truth':sha(GT_PATH),'original_script':sha(ORIGINAL),'original_summary':sha(OLD_SUMMARY),'original_error_review':sha(OLD_ROWS),'original_small_comparison':sha(OLD_SMALL),'per_class_summary':sha(AP_SUMMARY),'yolo640_reference':sha(OLD_AP)}
    for model,path in PREDS.items():hashes[model]=sha(path)
    probe_checkpoints={'yolo640':ROOT/'experiments/Y1_v2_yolov8s_640-2/weights/best.pt','fasterrcnn':ROOT/'experiments/F1_fasterrcnn_v2/best.pt'}
    for model,path in probe_checkpoints.items():
        if path.is_file(): hashes['probe_checkpoint_'+model]=sha(path)
    assert hashes['ground_truth']==aps['inputs']['ground_truth']['sha256']
    assert all(hashes[m]==aps['inputs'][m]['prediction_sha256'] for m in PREDS)
    assert hashes['yolo640_reference']==aps['inputs']['yolo640']['reference_sha256']
    old_inputs={k.replace(chr(92),'/'):v for k,v in old['inputs'].items()}
    assert hashes['ground_truth']==old_inputs['datasets/vn_signs_split_v2_reviewed/annotations/val.json']['sha256']
    for m,p in [('yolo1280','experiments/compare_yolo_640_1280_val/yolo1280_predictions.json'),('fasterrcnn','experiments/compare_yolo_frcnn_val/fasterrcnn_predictions.json')]: assert hashes[m]==old_inputs[p]['sha256']
    expected_names=['Cấm ngược chiều','Cấm dừng và đỗ','Cấm rẽ','Giới hạn tốc độ','Cấm còn lại','Nguy hiểm','Hiệu lệnh']
    assert [cats[i] for i in range(1,8)]==expected_names
    results={}; raw={}; per={}; states={}; matches={}; all_by_gt={a['id']:a for a in gt['annotations']}
    for model,p in preds.items():
        counts,rows,match,state,pc,bypred=original.analyse(gt,p);raw[model]=rows;states[model]=state;matches[model]=match
        c={k:counts.get(k,0) for k in ['GT','predictions','TP','FP','FN','wrong_class','localization','duplicate','background','other_unmatched','small_FN']}
        c.update(metrics(c['TP'],c['FP'],c['FN']));c.update(small_GT=len(small),small_TP=len(small)-c['small_FN'],small_recall=ratio(len(small)-c['small_FN'],len(small)),small_miss_rate=ratio(c['small_FN'],len(small)))
        image_pred_ids={x['image_id'] for x in p}; missing=sorted(ids-image_pred_ids); filtered_ids={x['image_id'] for x in p if x['score']>=original.CONF}
        c['prediction_before_filter']=len(p);c['images_without_any_saved_prediction']=missing;c['images_without_prediction_after_threshold']=len(ids-filtered_ids);results[model]=c
        assert c['GT']==c['TP']+c['FN']==1017 and c['TP']+c['FP']==c['predictions']
        assert c['FP']==sum(c[k] for k in ('wrong_class','localization','duplicate','background','other_unmatched'))
        assert c['small_TP']+c['small_FN']==826
        gtrows=[x for x in rows if x['record_type']=='ground_truth']; predrows=[x for x in rows if x['record_type']=='prediction']
        assert len(gtrows)==1017 and len(predrows)==c['predictions']
        tp=[x for x in predrows if x['outcome']=='TP']; assert len({x['gt_id'] for x in tp})==len(tp)
        assert all(preds[model][int(x['prediction_index'])]['score']>=.25 for x in predrows)
        byclass=[]
        for cid in sorted(cats):
            gr=[x for x in gtrows if x['gt_category_id']==cid];pr=[x for x in predrows if x['prediction_category_id']==cid]; t=sum(x['outcome']=='TP' for x in pr);f=sum(x['outcome']=='FP' for x in pr);fn=sum(x['outcome']=='FN' for x in gr);sm=[x for x in gr if x['is_small']];nonsmall=[x for x in gr if not x['is_small']]; st=sum(x['outcome']=='matched_GT' for x in sm);sn=len(sm)-st
            row={'class_id':cid,'class_name':cats[cid],'GT':len(gr),'predictions':len(pr),'TP':t,'FP':f,'FN':fn,**metrics(t,f,fn)}
            row.update({k:sum(x['error_type']==k for x in pr) for k in ('wrong_class','localization','duplicate','background','other_unmatched')});row.update({'small_GT':len(sm),'small_ratio':ratio(len(sm),len(gr)),'small_TP':st,'small_FN':sn,'small_recall':ratio(st,len(sm)),'small_miss_rate':ratio(sn,len(sm)),'non_small_recall':ratio(sum(x['outcome']=='matched_GT' for x in nonsmall),len(nonsmall))})
            assert row['TP']+row['FN']==row['GT'] and row['TP']+row['FP']==row['predictions'] and row['FP']==sum(row[k] for k in ('wrong_class','localization','duplicate','background','other_unmatched'));byclass.append(row)
        for key in ('GT','predictions','TP','FP','FN','wrong_class','localization','duplicate','background','other_unmatched','small_GT','small_TP','small_FN'): assert sum(x[key] for x in byclass)==c[key]
        per[model]=byclass
    for model in ('yolo1280','fasterrcnn'):
        for key in ('GT','predictions','TP','FP','FN','wrong_class','localization','duplicate','background','other_unmatched','small_FN'):
            assert results[model][key]==old['models'][model]['counts'][key],(model,key,results[model][key],old['models'][model]['counts'][key])
    # Compare each re-run GT state with previously saved original analysis.
    previous=table_rows(OLD_ROWS)
    for model in ('yolo1280','fasterrcnn'):
        saved={int(x['gt_id']):x['outcome']=='matched_GT' for x in previous if x['model']==model and x['record_type']=='ground_truth'}
        assert len(saved)==1017 and saved==states[model],f'Original GT-state mismatch: {model}'
    small_previous=table_rows(OLD_SMALL); assert len(small_previous)==826
    assert all(bool(int(x['yolo1280_tp']))==states['yolo1280'][int(x['gt_id'])] and bool(int(x['fasterrcnn_tp']))==states['fasterrcnn'][int(x['gt_id'])] for x in small_previous)
    csv_write('per_class_metrics.csv',per['yolo640'])
    csv_write('small_sign_metrics.csv',[{k:v for k,v in x.items() if k in ('class_id','class_name','GT','small_GT','small_ratio','small_TP','small_FN','small_recall','small_miss_rate','non_small_recall')} for x in per['yolo640']])
    selected=[dict(x) for x in raw['yolo640'] if x['record_type']=='prediction']; ground=[dict(x) for x in raw['yolo640'] if x['record_type']=='ground_truth']
    for x in selected:
        original_pred=preds['yolo640'][int(x['prediction_index'])]; x['prediction_score']=original_pred['score']; x['prediction_class_name']=cats[int(x['prediction_category_id'])]; x['gt_class_name']=cats[int(x['gt_category_id'])] if x['gt_category_id']!='' else ''
    for x in ground:
        x['gt_class_name']=cats[int(x['gt_category_id'])]
        if x['prediction_index']!='':x['prediction_score']=preds['yolo640'][int(x['prediction_index'])]['score']
    csv_write('prediction_review.csv',selected, list(selected[0])+['prediction_class_name','gt_class_name'])
    all_gt_fields=list(dict.fromkeys(k for row in ground for k in row));csv_write('ground_truth_review.csv',ground,all_gt_fields+['gt_class_name'] if 'gt_class_name' not in all_gt_fields else all_gt_fields)
    csv_write('error_breakdown.csv',[{'model':m,**{k:results[m][k] for k in ('wrong_class','localization','duplicate','background','other_unmatched','FP','FN')}} for m in PREDS])
    cols=('GT','prediction_before_filter','predictions','TP','FP','FN','precision','recall','f1','miss_rate','small_GT','small_TP','small_FN','small_recall','small_miss_rate')
    csv_write('three_config_comparison.csv',[{'model':m,**{k:results[m][k] for k in cols}} for m in PREDS])
    pcrows=[]
    for cid in sorted(cats):
        row={'class_id':cid,'class_name':cats[cid]}
        for metric in ('precision','recall','f1','small_recall'):
            vals={m:per[m][cid-1][metric] for m in PREDS}
            row.update({m+'_'+metric:vals[m] for m in PREDS})
            row['delta_1280_minus_640_'+metric]=vals['yolo1280']-vals['yolo640'] if vals['yolo1280'] is not None and vals['yolo640'] is not None else None
            row['delta_1280_minus_fasterrcnn_'+metric]=vals['yolo1280']-vals['fasterrcnn'] if vals['yolo1280'] is not None and vals['fasterrcnn'] is not None else None
        pcrows.append(row)
    csv_write('three_config_per_class_comparison.csv',pcrows)
    images={x['id']:x['file_name'] for x in gt['images']}; comparison=[];smrows=[]
    for a in sorted(gt['annotations'],key=lambda a:(a['image_id'],a['id'])):
        x=states['yolo640'][a['id']];y=states['yolo1280'][a['id']];f=states['fasterrcnn'][a['id']]; area=a['bbox'][2]*a['bbox'][3]
        group='both' if x and y else 'only_yolo640' if x else 'only_yolo1280' if y else 'neither'
        row={'image_id':a['image_id'],'file_name':images[a['image_id']],'gt_id':a['id'],'class_id':a['category_id'],'class_name':cats[a['category_id']],'bbox_xywh':json.dumps(a['bbox']),'area_px2':area,'is_small':int(area<1024),'yolo640_tp':int(x),'yolo1280_tp':int(y),'fasterrcnn_tp':int(f),'group':group}
        comparison.append(row)
        if area<1024:smrows.append(row)
    csv_write('yolo_resolution_gt_comparison.csv',comparison); csv_write('small_sign_comparison.csv',smrows)
    groupnames=('both','only_yolo640','only_yolo1280','neither');groups=[]
    for scope,items in [('all',comparison),('small',smrows)]+[(f'class_{cid}_all',[x for x in comparison if x['class_id']==cid]) for cid in sorted(cats)]+[(f'class_{cid}_small',[x for x in smrows if x['class_id']==cid]) for cid in sorted(cats)]:
        cnt=Counter(x['group'] for x in items); row={'scope':scope,'total':len(items),**{k:cnt[k] for k in groupnames}}; assert sum(row[k] for k in groupnames)==len(items);groups.append(row)
    csv_write('yolo_resolution_group_summary.csv',groups)
    assert len(comparison)==1017 and len(smrows)==826
    assert sum(x['small_GT'] for x in per['yolo640'])==826
    # Original saved small groups must match exactly (not just totals).
    check_original_small={int(x['gt_id']):x for x in small_previous}
    for x in smrows:
        oldrow=check_original_small[x['gt_id']];assert int(oldrow['yolo1280_tp'])==x['yolo1280_tp'] and int(oldrow['fasterrcnn_tp'])==x['fasterrcnn_tp']
    plots(results,per,groups,cats)
    checks={'passed':True,'thresholds':{'confidence':.25,'iou':.5,'localization_min_iou':.1,'small_area_px2_exclusive_upper':1024},'counts':{'images':441,'ground_truth':1017,'small_ground_truth':826,'classes':7},'input_sha256':hashes,'sha256_matches_per_class_summary':True,'original_error_analysis_reproduced_counts_and_per_gt':True,'original_small_sign_comparison_reproduced':True,'one_to_one_TP':True,'all_prediction_thresholds_checked':True,'class_totals_match_overall':True,'small_totals_match_overall':True,'groups_sum_to_ground_truth':True,'sources':['validation v2 only'],'images_without_any_prediction':{m:results[m]['images_without_any_saved_prediction'] for m in PREDS},'manual_probe_observations_not_rerun_by_this_script':{'yolo640':{'image_id':6821,'file_name':'6821.png','repeat_inference_boxes_at_conf_0_001':0,'note':'Observed one-image rerun with saved checkpoint and original inference settings; not automatically rerun by this script; does not prove original run history.'},'fasterrcnn':{'image_id':10785,'file_name':'10785.png','repeat_inference_boxes_at_conf_0_001':0,'note':'Observed one-image rerun with saved checkpoint and original inference settings; not automatically rerun by this script; does not prove original run history.'}}}
    summary={'validation':'v2','dataset':{'images':441,'ground_truth':1017,'small_ground_truth':826,'classes':7},'method':'experiments/error_analysis_v2/run_error_analysis.py::analyse imported without modification','undefined_ratio':None,'inputs':{m:str(p.relative_to(ROOT)) for m,p in PREDS.items()},'overall':results,'yolo640_per_class':per['yolo640'],'resolution_groups':groups,'error_definitions':old['definitions'],'limitations':['Predictions and ground truth have hashes matching previous per-class analysis; checkpoint-to-JSON provenance not cryptographically established.','Small Recall at fixed threshold is not COCO AP_small.','640 versus 1280 comparison is observational: training batch also changed, not a fully controlled ablation.','Error categories are heuristic and wrong class/localization FP may also correspond to FN.']}
    jwrite('validation_checks.json',checks); jwrite('summary.json',summary)
    notes(results,per,groups)
    print(json.dumps({'overall':results,'groups':groups[:2],'all_checks':'PASS'},ensure_ascii=False,indent=2))

def plots(results,per,groups,cats):
    figdir=OUT/'figures';figdir.mkdir(exist_ok=True);plt.rcParams['font.family']='DejaVu Sans'; models=['yolo640','yolo1280','fasterrcnn'];labels=['YOLO 640','YOLO 1280','Faster R-CNN']; colors=['#477ab0','#ed8c2b','#45a06c']; x=np.arange(3)
    def grouped_plot(filename,title,series,unit,percent=False):
        fig,ax=plt.subplots(figsize=(9,5.5));width=.8/len(series)
        for j,(name,vals) in enumerate(series):
            bars=ax.bar(x+(j-(len(series)-1)/2)*width,vals,width,label=name)
            ax.bar_label(bars,fmt='%.1f' if percent else '%.0f',padding=2,fontsize=8)
        ax.set_xticks(x,labels);ax.set_ylabel(unit);ax.set_title(title);ax.grid(axis='y',alpha=.2);ax.legend();ax.margins(y=.18);fig.tight_layout();fig.savefig(figdir/filename,dpi=300,bbox_inches='tight');plt.close(fig)
    grouped_plot('tp_fp_fn_comparison.png','So sánh TP, FP và FN',[(k,[results[m][k] for m in models]) for k in ('TP','FP','FN')],'Số box')
    grouped_plot('precision_recall_f1_comparison.png','Chỉ số tại confidence 0,25 và IoU 0,50',[(name,[results[m][key]*100 for m in models]) for key,name in [('precision','Precision'),('recall','Recall'),('f1','F1')]],'Tỷ lệ (%)',True)
    grouped_plot('small_tp_fn_comparison.png','Phát hiện biển nhỏ: 826 GT',[(name,[results[m][key] for m in models]) for key,name in [('small_TP','Small TP'),('small_FN','Small FN')]],'Số GT')
    grouped_plot('error_type_comparison.png','Phân loại FP theo quy tắc Error Analysis v2',[(label,[results[m][key] for m in models]) for key,label in [('wrong_class','Nhầm lớp'),('localization','Định vị'),('duplicate','Trùng'),('background','Nền'),('other_unmatched','Khác')]],'Số prediction FP')
    for metric,label in [('precision','Precision'),('recall','Recall'),('f1','F1-score'),('small_recall','Small Recall')]:
        fig,ax=plt.subplots(figsize=(11,6)); yy=np.arange(7);h=.24
        for i,m in enumerate(models):
            vals=[(p[metric]*100 if p[metric] is not None else 0) for p in per[m]];bars=ax.barh(yy+(i-1)*h,vals,h,label=labels[i],color=colors[i]);ax.bar_label(bars,fmt='%.1f',padding=2,fontsize=7)
        ax.set_yticks(yy,[cats[c] for c in sorted(cats)]);ax.invert_yaxis();ax.set_xlim(0,110);ax.set_xlabel('Tỷ lệ (%)');ax.set_title(label+' theo lớp — validation v2');ax.legend(loc='lower right');ax.grid(axis='x',alpha=.2);fig.tight_layout();fig.savefig(figdir/(metric+'_per_class.png'),dpi=300,bbox_inches='tight');plt.close(fig)
    g=next(x for x in groups if x['scope']=='small');keys=['both','only_yolo640','only_yolo1280','neither']; names=['Cả hai','Chỉ 640','Chỉ 1280','Cả hai bỏ sót']; vals=[g[k] for k in keys];fig,ax=plt.subplots(figsize=(8,5.5));bars=ax.bar(names,vals,color=['#4e9c68','#4c78a8','#f58518','#b54c4c']);ax.bar_label(bars,labels=[f'{v} ({v/g["total"]*100:.1f}%)' for v in vals],padding=3);ax.set_ylabel('Số GT biển nhỏ');ax.set_title('Đối chiếu YOLO 640/1280 — 826 biển nhỏ');ax.margins(y=.2);fig.tight_layout();fig.savefig(figdir/'yolo_resolution_small_sign_groups.png',dpi=300,bbox_inches='tight');plt.close(fig)

def notes(results,per,groups):
    g=next(x for x in groups if x['scope']=='all');s=next(x for x in groups if x['scope']=='small')
    rank=sorted([(per['yolo1280'][i]['recall']-per['yolo640'][i]['recall'],per['yolo640'][i]['class_name']) for i in range(7)],reverse=True)
    ranksmall=sorted([(per['yolo1280'][i]['small_recall']-per['yolo640'][i]['small_recall'],per['yolo640'][i]['class_name']) for i in range(7)],reverse=True)
    text=['# Nhận xét thực nghiệm — validation v2','',f"- YOLO 640: TP={results['yolo640']['TP']}, FP={results['yolo640']['FP']}, FN={results['yolo640']['FN']}; small TP/FN={results['yolo640']['small_TP']}/{results['yolo640']['small_FN']}.",f"- Trên toàn bộ GT: 1280 phát hiện thêm {g['only_yolo1280']} box mà 640 không đạt, trong khi 640 phát hiện {g['only_yolo640']} box mà 1280 không đạt; {g['neither']} box cả hai không đạt.",f"- Trên biển nhỏ: 1280 phát hiện thêm {s['only_yolo1280']} box, 640 phát hiện riêng {s['only_yolo640']} box; {s['neither']} box cả hai không đạt.",f"- Chênh lệch recall lớn nhất: {rank[0][1]} ({rank[0][0]*100:+.2f} điểm phần trăm).",f"- Chênh lệch small recall lớn nhất: {ranksmall[0][1]} ({ranksmall[0][0]*100:+.2f} điểm phần trăm).",'', 'Các kết quả dùng confidence ≥0,25 và IoU ≥0,50; FP được phân loại bằng quy tắc gốc. Small Recall không phải AP_small. Mỗi FP nhầm lớp/định vị có thể đồng thời liên quan đến một FN, không cộng hai loại như sự kiện độc lập.','', 'Đây là đối chiếu thực nghiệm đã có; vì batch huấn luyện thay đổi cùng độ phân giải, không thể quy toàn bộ khác biệt cho độ phân giải. Nguyên nhân các lỗi cụ thể cần kiểm tra thủ công, không được suy ra từ số đếm.']
    (OUT/'analysis_notes.md').write_text('\n'.join(text)+'\n',encoding='utf8')
if __name__=='__main__':main()
