from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
def curves(output):
    output=Path(output); df=pd.read_csv(output/'training.csv')
    for name,cols in [('total_loss',['total']),('loss_components',[c for c in df if c.startswith('weighted_')]),('classification_accuracy',['accuracy'])]:
        fig,ax=plt.subplots(figsize=(5,3));
        for c in cols: ax.plot(df.step,df[c].rolling(20,min_periods=1).mean(),label=c)
        ax.set(xlabel='Optimization step',ylabel=name.replace('_',' ')); ax.legend(fontsize=7); fig.tight_layout()
        for ext in ('pdf','png'): fig.savefig(output/f'{name}.{ext}',dpi=300)
        plt.close(fig)
