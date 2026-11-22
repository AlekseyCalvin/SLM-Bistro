import AppKit

// NSTableView instantiates only the visible rows, even when a model library or
// tool registry contains thousands of options.
final class NativeMultiSelect:NSObject,NSTableViewDataSource,NSTableViewDelegate,NSTextFieldDelegate {
    let view=stack(.vertical,4);private let table=NSTableView();private let items:[(String,Any)]
    private var visible:[Int];private var selected:[Any]
    var onChange:(([Any])->Void)?
    init(items:[(String,Any)],selected:[Any],enabled:Bool){
        self.items=items;self.selected=selected;visible=Array(items.indices);super.init()
        let search=NSTextField();search.placeholderString="Filter options…";search.font=mono(11);search.delegate=self;view.addArrangedSubview(search);search.widthAnchor.constraint(equalTo:view.widthAnchor).isActive=true
        let column=NSTableColumn(identifier:NSUserInterfaceItemIdentifier("choice"));table.addTableColumn(column);table.headerView=nil;table.rowHeight=25;table.backgroundColor=panelColor;table.delegate=self;table.dataSource=self;table.isEnabled=enabled
        let scroller=NSScrollView();scroller.documentView=table;scroller.hasVerticalScroller=true;scroller.drawsBackground=false;view.addArrangedSubview(scroller)
        scroller.widthAnchor.constraint(equalTo:view.widthAnchor).isActive=true;scroller.heightAnchor.constraint(equalToConstant:min(220,max(100,CGFloat(items.count)*25))).isActive=true
    }
    var value:[Any]{selected}
    func numberOfRows(in tableView:NSTableView)->Int{visible.count}
    func tableView(_ tableView:NSTableView,viewFor tableColumn:NSTableColumn?,row:Int)->NSView?{
        guard row>=0,row<visible.count else{return nil};let index=visible[row],item=items[index]
        let identifier=NSUserInterfaceItemIdentifier("choice")
        let button=(tableView.makeView(withIdentifier:identifier,owner:self) as? NSButton) ?? NSButton(checkboxWithTitle:"",target:self,action:#selector(toggle(_:)))
        button.identifier=identifier;button.target=self;button.action=#selector(toggle(_:));button.tag=index;button.title=item.0;button.font=font();button.state=selected.contains{NSObjectEqual($0,item.1)} ? .on : .off
        return button
    }
    @objc private func toggle(_ sender:NSButton){
        guard items.indices.contains(sender.tag) else{return};let value=items[sender.tag].1
        selected.removeAll{NSObjectEqual($0,value)};if sender.state == .on{selected.append(value)};onChange?(selected)
    }
    func controlTextDidChange(_ n:Notification){
        guard let field=n.object as? NSTextField else{return};let q=field.stringValue.trimmingCharacters(in:.whitespacesAndNewlines).lowercased()
        visible=q.isEmpty ? Array(items.indices) : items.indices.filter{items[$0].0.lowercased().contains(q)};table.reloadData()
    }
}

final class NativeComboDelegate:NSObject,NSComboBoxDelegate,NSComboBoxDataSource {
    weak var field:NSComboBox?;let component:Component;var items:[(String,Any)];let onChange:(Any)->Void
    init(_ field:NSComboBox,_ component:Component,_ items:[(String,Any)],_ onChange:@escaping(Any)->Void){self.field=field;self.component=component;self.items=items;self.onChange=onChange}
    func title(_ value:Any)->String{items.first{NSObjectEqual($0.1,value)}?.0 ?? string(value)}
    func resolve()->Any{
        guard let field=field else{return component.value}
        if let item=items.first(where:{$0.0==field.stringValue}){return item.1}
        if component.props["allow_custom_value"] as? Bool == true{return field.stringValue}
        field.stringValue=title(component.value);return component.value
    }
    func numberOfItems(in comboBox:NSComboBox)->Int{items.count}
    func comboBox(_ comboBox:NSComboBox,objectValueForItemAt index:Int)->Any?{items.indices.contains(index) ? items[index].0 : nil}
    func comboBox(_ comboBox:NSComboBox,indexOfItemWithStringValue value:String)->Int{items.firstIndex{$0.0==value} ?? NSNotFound}
    func comboBox(_ comboBox:NSComboBox,completedString value:String)->String?{items.first{$0.0.range(of:value,options:[.caseInsensitive,.anchored]) != nil}?.0}
    func comboBoxSelectionDidChange(_ n:Notification){DispatchQueue.main.async{[weak self] in guard let self=self else{return};self.onChange(self.resolve())}}
    func controlTextDidEndEditing(_ n:Notification){onChange(resolve())}
}
