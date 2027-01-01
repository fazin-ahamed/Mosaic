items=[
        'Rewrite this Python module in full, changing only factor_11 to factor_eleven. Return only code.\n' + ''.join(f'def factor_{i}(x):\n    return (x + {i}) * {i+3}\n\n' for i in range(25)),
        'Reproduce these records verbatim except change north to west. No commentary.\n' + ''.join(f'Order {i} from north warehouse assigned to shelf {i*7} for April.\n' for i in range(25)),
        'Return the complete text below, correcting the spelling of recieve. No commentary.\n'+''.join(f'Section {i}. The inspector must recieve the signed invoice before releasing crate {i*3}.\n' for i in range(24))]
