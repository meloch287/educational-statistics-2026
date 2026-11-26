import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as pl
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from pathlib import Path
import numpy as np,pandas as pd
STYLE = {'font.family':'DejaVu Sans','font.size':11.3,'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.labelcolor':'#181818','text.color':'#171717','xtick.color':'#222222','ytick.color':'#222222','xtick.major.size':0,'ytick.major.size':0,'axes.axisbelow':True,'axes.titleweight':'bold','axes.titlesize':12,'axes.titlepad':11,'xtick.major.pad':6,'ytick.major.pad':6,'savefig.dpi':220,'axes.labelsize':11.5}
d=Path('data/processed')
out=Path('figures')
def data(s):return pd.read_csv(d/(s+'.csv'))
def f(x,n=1):return f'{x:.{n}f}'.replace('.',',').replace('−','-')
def N(x):return f'{int(x):,}'.replace(',',' ')
def save(n):
 out.mkdir(exist_ok=True)
 pl.savefig(out/f'{n}.png',bbox_inches='tight',pad_inches=0.08,facecolor='white');pl.close()
dark='#202020';gray='#bababa'
def grid(a,axis='x'):
 a.grid(axis=axis,color='#cfcfcf',lw=.65,linestyle=':')
def legend(a,labels,pos=1.04):
 h=[Line2D([0],[0],marker=m,markersize=7,color=dark,mfc=c,linestyle='none') for m,c in [('o',dark),('s','white')]]
 a.legend(h,labels,loc='lower center',frameon=False,ncol=2,bbox_to_anchor=(.5,pos),handletextpad=.1,columnspacing=2)
def err(a,k,y,values,lo,hi):
 a.errorbar(values,y,xerr=[np.array(values)-np.array(lo),np.array(hi)-np.array(values)],fmt='os'[k],ms=6,mec=dark,markerfacecolor=[dark,'white'][k],color=dark,elinewidth=1.3,capsize=3,lw=0)

@pl.rc_context(STYLE)
def chart1():
    s=data('sfu/cohort_composition')
    fig,a=pl.subplots(figsize=(7,2.5))
    for j,r in s.iterrows():
     y=3-j;x=100*r.unresolved_rate
     a.barh(y,x,color=dark,height=.56);a.barh(y,100-x,left=x,color='#d5d5d5',height=.56)
     a.text(x+1.5,y,f(x,2)+'%',va='center',fontweight='bold')
    a.set_yticks(range(3,-1,-1),['Обучение, осень','Обучение, весна','Тест, осень','Тест, весна'])
    for j,r in s.iterrows():a.text(103,3-j,N(r.unresolved_n)+' из '+N(r.n),va='center')
    a.set_xlim(0,100);a.set_xticks([0,25,50,75,100]);a.set_xlabel('Доля студентов с задолженностью после пересдачи, %')
    a.legend([pl.Rectangle((0,0),1,1,color=i) for i in [dark,'#d5d5d5']],['Осталась задолженность','Задолженность ликвидирована'],loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,1.01))
    save(1)

@pl.rc_context(STYLE)
def chart2():
    b=data('texts/tfidf').set_index('id');v=b.values;v=v/np.linalg.norm(v,axis=1)[:,None];m=v@v.T
    fig,a=pl.subplots(figsize=(6.15,3.25));a.imshow(m,cmap='Greys',aspect='auto',vmin=0,vmax=.34)
    names=['Внеучебные занятия','Трудности адаптации','Благополучие','Учебное поведение','Списывание','Связь с вузом','Первое поколение','Работа и учёба']
    a.set_yticks(range(8),[f'{i+1}. '+n for i,n in enumerate(names)])
    a.set_xticks(range(8),range(1,9));a.xaxis.tick_top()
    for i,j in np.ndindex(m.shape):a.text(j,i,f(m[i,j],2),color='white' if m[i,j]>.18 else 'black',va='center',ha='center',fontsize=10.3)
    save(2)

@pl.rc_context(STYLE)
def chart3():
    l=data('orel/level_comparison_summary')
    fig,a=pl.subplots(figsize=(7.1,2.65))
    for k in [0,1]:
     t=l.iloc[k::2];y=np.arange(2,-1,-1)+(.17-k*.34)
     err(a,k,y,t.mean_pct,t.ci_low_pct,t.ci_high_pct)
     for yy,x in zip(y,t.mean_pct):a.text(103,yy,f(x,2)+'%',va='center',fontsize=11)
    a.set_yticks([2,1,0],[r.level+' (n = '+str(r.n_programs)+')' for _,r in l.iloc[::2].iterrows()])
    a.set_xlim(0,100);a.set_ylim(-.52,2.52);a.set_xlabel('Средняя доля студентов по программам, %');grid(a)
    legend(a,['Абсолютная успеваемость','Качественная успеваемость'],.995);
    save(3)

@pl.rc_context(STYLE)
def chart4():
    l=data('orel/paired_change_summary')
    fig,a=pl.subplots(figsize=(7,2.25))
    for k in [0,1]:
     t=l.iloc[k::2];y=np.array([1,0])+(.165-k*.33)
     err(a,k,y,t.mean_change_pp,t.ci_low_pp,t.ci_high_pp)
     for yy,x in zip(y,t.mean_change_pp):a.text(4.8,yy,('+' if x>0 else '')+f(x,2),va='center')
    a.set_yticks([1,0],['2023/24 (n = 154)','2024/25 (n = 137)']);a.set_ylim(-.44,1.44);a.set_xlim(-4,4.5)
    a.set_xlabel('Летняя сессия минус зимняя, п. п.');a.axvline(0,color='0.3',lw=1);grid(a)
    legend(a,['Абсолютная успеваемость','Качественная успеваемость'],1);
    save(4)

@pl.rc_context(STYLE)
def chart5():
    fig,axs=pl.subplots(1,2,figsize=(9,3),gridspec_kw={'wspace':.32})
    for a,path,labels,title in zip(axs,['gpa_outcome_rates','debt_outcome_rates'],[['0','(0; 3,5)','[3,5; 4)','[4; 4,5)','[4,5; 5]'],['1','2','3-4','5-8','9+']],['Средний балл до пересдач','Несданные экзамены и зачёты']):
     b=data('sfu/'+path)
     for k in range(2):
      t=b[b.ac_year==k+1];y=np.arange(4,-1,-1)+(.185-.37*k)
      err(a,k,y,100*t.unresolved_rate,100*t.ci_low,100*t.ci_high)
      for yy,x,hi in zip(y,t.unresolved_rate,t.ci_high):a.text(hi*100+2,yy,f(x*100),va='center',fontsize=10.3)
     a.set_xlim(0,100);a.set_ylim(-.52,4.52);a.set_title(title);grid(a);a.set_yticks([4,3,2,1,0],labels);a.set_xticks([0,25,50,75,100]);a.set_xlabel('С задолженностью, %')
    fig.legend([Line2D([],[],marker=m,mfc=fc,color=dark,ls='none',ms=7) for m,fc in [('o',dark),('s','white')]],['Обучающая выборка','Тестовая выборка'],loc='lower center',bbox_to_anchor=(.5,.99),ncol=2,frameon=False)
    save(5)

@pl.rc_context(STYLE)
def chart10():
    t=data('sfu/model_metrics')
    fig,axs=pl.subplots(1,2,figsize=(8.8,2.8),gridspec_kw={'wspace':.12},sharey=True)
    for idx,(a,keys,labs) in enumerate(zip(axs,[['roc_auc','average_precision'],['balanced_accuracy','f1']],[['ROC-AUC','AP'],['Сбаланс. точность','F1']])):
     for k in range(2):
      y=np.arange(3,-1,-1)+.176-.352*k
      a.barh(y,t[keys[k]],height=.29,color=[dark,gray][k],label=labs[k])
      for yy,x in zip(y,t[keys[k]]):a.text(x+.023,yy,f(x,3),va='center',fontsize=10.5)
     a.set_xlim(0,1);a.set_ylim(-.52,3.52);a.set_xticks(np.arange(5)/4,['0','0,25','0,50','0,75','1']);grid(a)
     a.set_yticks([3,2,1,0],['Базовый прогноз','Логистическая\nрегрессия','Дерево решений','Случайный лес'])
     a.legend(frameon=False,ncol=2,loc='lower center',bbox_to_anchor=(.5,.99),handlelength=1,columnspacing=1,handletextpad=.45,fontsize=11)
     a.set_xlabel(['Ранжирование по риску','Классификация при пороге 0,5'][idx])
    save(10)

@pl.rc_context(STYLE)
def chart11():
    t=data('sfu/permutation_importance').nlargest(8,'importance_mean')
    names={'initial_debt_count':'Несданные экзамены и зачёты','year_of_study':'Курс','GPA_previous_sem':'Средний балл','score_week_18_previous_sem':'Баллы в LMS за семестр','active_clicks_week_18_previous_sem':'Действия в LMS за семестр','GPA_zero':'Нулевой средний балл','effective_clicks_week_18_previous_sem':'Результативные действия в LMS','active_clicks_week_4':'Действия к 4-й неделе','effective_clicks_week_4':'Результативные действия к 4-й неделе'}
    fig,a=pl.subplots(figsize=(6.65,3.2));y=np.arange(7,-1,-1)
    a.barh(y,t.importance_mean,xerr=t.importance_std,color='#585858',height=.54,capsize=3,ecolor='black')
    a.set_yticks(y,[names[x] for x in t.feature]);grid(a)
    for yy,x in zip(y,t.importance_mean):a.text(.098,yy,f(x,4),va='center',fontsize=11)
    a.set_xlim(0,.096);a.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f(x,2)));a.set_xlabel('Среднее снижение AP при перестановке признака')
    save(11)

@pl.rc_context(STYLE)
def chart6():
    import json
    case=json.loads(Path('data/reference/orel_dropout_cases.json').read_text())[0]
    both=[case['winter'],case['summer']]
    get=lambda k:[row[k] for row in both]
    fig,axs=pl.subplots(1,2,figsize=(8.7,2.8),gridspec_kw={'wspace':.26})
    for a,labs,vals,ylim,tit in [(axs[0],['Число студентов','Сдали сессию'],[get('denominator_n'),get('passed_n')],20,'Численность, чел.'),(axs[1],['АУ и КУ'],[get('absolute_pct_reported')],115,'Успеваемость, %')]:
     for k,v in enumerate(vals):
      x=np.arange(2)+(k-.5)*.36 if len(vals)>1 else np.arange(2)
      a.bar(x,v,width=.34 if len(vals)>1 else .5,color=[dark,gray][k],label=labs[k])
      for xx,z in zip(x,v):a.text(xx,z+ylim*.025,str(z).replace('.',',')+('%' if ylim>50 else ''),ha='center',fontsize=11)
     a.set_ylim(0,ylim);a.set_xticks([0,1],['Зима 2025','Лето 2025']);a.set_title(tit);grid(a,'y')
     a.legend(ncol=2,frameon=False,loc='upper center',bbox_to_anchor=(.5,-.14),handlelength=1,handletextpad=.35,columnspacing=.9,fontsize=10.5)
    save(6)

@pl.rc_context(STYLE)
def chart7():
    t=data('vpo_levels')
    t=t[t.region=='Российская Федерация']
    fig,a=pl.subplots(figsize=(7.25,2.85))
    for label,m,ls in [('Бакалавриат','o','-'),('Специалитет','s',':'),('Магистратура','^','-.')]:
     v=t[t.level==label].sort_values('year')
     a.plot(v.year,v.rate,ls=ls,marker=m,lw=1.6,ms=6.5,color=dark,label=label)
     for x,y in zip(v.year,v.rate):a.text(x,y+2.3 if m!='s' else y-5.0,f(y,2),ha='center',size=10.5)
    a.set(xlim=(2023.8,2026.2),ylim=(22,74),xticks=[2024,2025,2026],xlabel='Год свода ВПО-1',ylabel='На 1 000 студентов')
    grid(a,'y');a.legend(ncol=3,loc='lower center',bbox_to_anchor=(.5,.98),frameon=False,fontsize=11)
    save(7)

@pl.rc_context(STYLE)
def chart8():
    t=data('vpo_levels')
    t=t[(t.region=='Российская Федерация')&(t.year==2026)]
    c=['academic_n','voluntary_n','other_n','transfer_n','switch_n','payment_n','discipline_n','health_n']
    v=t[c].sum()
    labs=['Неуспеваемость','Добровольное прекращение учёбы','Другие причины','Перевод в другой вуз','Смена формы обучения','Просрочка оплаты','Дисциплинарное взыскание','Болезнь']
    fig,a=pl.subplots(figsize=(8.1,3.15))
    p=100*v/v.sum()
    a.barh(range(7,-1,-1),p,color=[dark]+['#969696']*7,height=.58)
    a.set_yticks(range(7,-1,-1),labs)
    a.set(xlim=(0,39),xlabel='Доля среди всех выбывших, %')
    for i,(x,n) in enumerate(zip(p,v)):
     a.text(x+.45,7-i,f(x,2)+'%',va='center',size=10.5)
     a.text(39,7-i,N(n),ha='left',va='center',size=10.5)
    grid(a)
    save(8)

@pl.rc_context(STYLE)
def chart9():
    t=data('vpo_regions').pivot(index='region',columns='year',values='rate').dropna()
    fig,a=pl.subplots(figsize=(7.4,3.32));a.plot([0,140],[0,140],ls='--',color='0.35',lw=1.1)
    for x,m,fc,title in [(t[2026]>t[2024],'^',dark,'Рост'),(t[2026]<t[2024],'o','white','Снижение')]:
     a.scatter(t.loc[x,2024],t.loc[x,2026],s=30,edgecolors=dark,facecolors=fc,marker=m,label=title+' ('+str(int(x.sum()))+')',linewidths=.95)
    a.set_xlim(0,140);a.set_ylim(0,140);a.set_xlabel('Свод 2024 года, на 1 000 студентов');a.set_ylabel('Свод 2026 года, на 1 000 студентов');grid(a,'both');a.legend(loc='lower right',frameon=False,handletextpad=.15)
    save(9)

@pl.rc_context(STYLE)
def chart12():
    t=data('quota')
    fig,a=pl.subplots(figsize=(7.7,2.8))
    y=np.arange(2,-1,-1)
    for k,(col,name) in enumerate([('simple','По числу задолженностей'),('forest','По прогнозу случайного леса')]):
     p=100*t[col]/t.n
     a.barh(y+.18-.36*k,p,height=.30,color=[dark,gray][k],label=name)
     for yy,x,n in zip(y+.18-.36*k,p,t[col]):a.text(x+1,yy,f(x,2)+'% ('+N(n)+')',va='center',size=10.6)
    a.set_yticks(y,[N(n)+' мест' for n in t.n]);a.set_xlim(0,84);a.set_xticks([0,20,40,60,80]);grid(a)
    a.set_xlabel('Доля студентов с сохранившейся задолженностью в списке, %')
    a.legend(ncol=2,loc='lower center',bbox_to_anchor=(.5,.98),frameon=False,fontsize=10.5,columnspacing=1.2)
    save(12)

def draw(n):
    globals()[f'chart{n}']()
    return str(out / f'{n}.png')
