PALETTE=['#176B5B','#5C9C86','#D8AD62','#C97861','#A8BDAA','#547A8A']
def style(fig,title=None):
    fig.update_layout(template='plotly_white',paper_bgcolor='#F7F3EA',plot_bgcolor='#FFFCF6',
      font=dict(family='Aptos, Arial',color='#17352F'),title=title,margin=dict(l=30,r=25,t=60,b=35))
    fig.update_xaxes(showgrid=False); fig.update_yaxes(gridcolor='#E9E1D4')
    return fig
